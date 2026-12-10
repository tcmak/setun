/*
 * setun_de10_bridge.c — Zero-dependency C99 DE10-Nano /dev/mem hardware probe
 * and LiteX Etherbone-over-TCP server (`eb-tcp://192.168.10.2:1234`).
 *
 * Build on Terasic DE10-Nano (Cortex-A9 Linux):
 *   gcc -std=c99 -O2 -Wall -Wextra setun_de10_bridge.c -o setun_de10_bridge
 *
 * Modes:
 *   ./setun_de10_bridge --probe          Verify FPGA User Mode, enable HPS bridges,
 *                                        probe ctrl_scratch, read SoC identifier & info.
 *   ./setun_de10_bridge --serve [1234]   Serve LiteX Etherbone TCP on port 1234 for
 *                                        `setun run|bench|load-weights --backend board`.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

/* Cyclone V HPS physical register addresses */
#define CYCV_FPGAMGR_BASE   0xFF706000u
#define CYCV_RSTMGR_BASE    0xFFD05000u
#define CYCV_RSTMGR_BRG_OFF 0x0000001Cu  /* brgmodrst: bit0=hps2fpga, bit1=lwhps2fpga, bit2=f2h */
#define CYCV_SDR_BASE       0xFFC25000u
#define CYCV_SDR_PORT_OFF   0x00000080u  /* fpgaportrst: 0x1ff enables f2h_sdram0 cmd+rw */

/* SetunDE10NanoSoC physical & SoC bus windows */
#define DE10_CSR_PHYS_BASE  0xFF200000u
#define DE10_CSR_SIZE       0x00010000u
#define DE10_RAM_PHYS_BASE  0x20000000u
#define DE10_RAM_SIZE       0x20000000u  /* 512 MiB: 0x2000_0000 .. 0x3FFF_FFFF */

#define SOC_CSR_BASE        0x00000000u
#define SOC_RAM_BASE        0x40000000u

/* SetunDE10NanoSoC canonical CSR byte offsets (from build/fpga/de10nano/csr.json) */
#define CSR_CTRL_SCRATCH_OFF    0x0004u
#define CSR_CTRL_BUS_ERR_OFF    0x0008u
#define CSR_IDENT_MEM_OFF       0x0800u
#define CSR_ACCEL_CFG_OFF       0x1004u
#define CSR_ACCEL_STATUS_OFF    0x1010u
#define CSR_ACCEL_INFO_OFF      0x1008u

struct bridge_ctx {
    int mem_fd;
    volatile uint8_t *csr_mm;
    volatile uint8_t *ram_mm;
    uint32_t csr_size;
    uint32_t ram_size;
    int mock_mode;
};

static uint32_t be32_read(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | ((uint32_t)p[3]);
}

static void be32_write(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

static int phys_reg_rw(int fd, uint32_t phys_addr, int do_write, uint32_t wval, uint32_t *rval) {
    uint32_t page_base = phys_addr & ~0xFFFu;
    uint32_t page_off  = phys_addr & 0xFFFu;
    void *map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)page_base);
    if (map == MAP_FAILED) {
        perror("[setun-bridge] mmap HPS control page");
        return -1;
    }
    volatile uint32_t *reg = (volatile uint32_t *)((volatile uint8_t *)map + page_off);
    if (do_write) {
        *reg = wval;
        __sync_synchronize();
    }
    if (rval) {
        *rval = *reg;
    }
    munmap(map, 4096);
    return 0;
}

static int check_and_enable_hps_bridges(int fd) {
    uint32_t stat = 0, brg = 0, port = 0;
    if (phys_reg_rw(fd, CYCV_FPGAMGR_BASE, 0, 0, &stat) != 0) return -1;
    uint32_t mode = stat & 0x7u;
    uint32_t msel = (stat >> 3) & 0x1Fu;
    printf("[setun-bridge] fpgamgr_stat = 0x%08" PRIx32 " (mode=%" PRIu32 " msel=0x%02" PRIx32 ")\n",
           stat, mode, msel);
    if (mode != 4u) {
        fprintf(stderr,
                "[setun-bridge] ERROR: Cyclone V FPGA is NOT in User Mode (expected mode=4, got %" PRIu32 ").\n"
                "               Refusing lwhps2fpga access to avoid AXI hang. Check /mnt/boot/de10-nano.rbf.\n",
                mode);
        return -1;
    }

    if (phys_reg_rw(fd, CYCV_RSTMGR_BASE + CYCV_RSTMGR_BRG_OFF, 0, 0, &brg) != 0) return -1;
    if ((brg & 0x2u) != 0u) {
        uint32_t new_brg = brg & ~0x2u; /* Clear bit 1 to take lwhps2fpga out of reset */
        printf("[setun-bridge] Releasing lwhps2fpga reset: brgmodrst 0x%08" PRIx32 " -> 0x%08" PRIx32 "\n",
               brg, new_brg);
        if (phys_reg_rw(fd, CYCV_RSTMGR_BASE + CYCV_RSTMGR_BRG_OFF, 1, new_brg, &brg) != 0) return -1;
    }
    printf("[setun-bridge] brgmodrst    = 0x%08" PRIx32 " (lwhps2fpga_enabled=%d)\n",
           brg, ((brg & 0x2u) == 0u) ? 1 : 0);

    if (phys_reg_rw(fd, CYCV_SDR_BASE + CYCV_SDR_PORT_OFF, 0, 0, &port) != 0) return -1;
    if ((port & 0x1FFu) != 0x1FFu) {
        uint32_t new_port = port | 0x1FFu; /* Enable f2h_sdram0 cmd + read/write ports */
        printf("[setun-bridge] Enabling f2h_sdram0 ports: fpgaportrst 0x%08" PRIx32 " -> 0x%08" PRIx32 "\n",
               port, new_port);
        if (phys_reg_rw(fd, CYCV_SDR_BASE + CYCV_SDR_PORT_OFF, 1, new_port, &port) != 0) return -1;
    }
    printf("[setun-bridge] fpgaportrst  = 0x%08" PRIx32 " (f2h_sdram0_enabled=%d)\n",
           port, ((port & 0x1FFu) == 0x1FFu) ? 1 : 0);
    return 0;
}

static uint32_t bus_read32(struct bridge_ctx *ctx, uint32_t addr) {
    if ((addr & 0x3u) != 0u) return 0xDEAD0001u;
    if (addr >= SOC_RAM_BASE && (uint64_t)addr + 4u <= (uint64_t)SOC_RAM_BASE + ctx->ram_size) {
        uint32_t off = addr - SOC_RAM_BASE;
        return *(volatile uint32_t *)(ctx->ram_mm + off);
    }
    if ((uint64_t)addr + 4u <= (uint64_t)ctx->csr_size) {
        uint32_t off = addr - SOC_CSR_BASE;
        return *(volatile uint32_t *)(ctx->csr_mm + off);
    }
    return 0xDEADBEEFu;
}

static void bus_write32(struct bridge_ctx *ctx, uint32_t addr, uint32_t val) {
    if ((addr & 0x3u) != 0u) return;
    if (addr >= SOC_RAM_BASE && (uint64_t)addr + 4u <= (uint64_t)SOC_RAM_BASE + ctx->ram_size) {
        uint32_t off = addr - SOC_RAM_BASE;
        *(volatile uint32_t *)(ctx->ram_mm + off) = val;
        return;
    }
    if ((uint64_t)addr + 4u <= (uint64_t)ctx->csr_size) {
        uint32_t off = addr - SOC_CSR_BASE;
        *(volatile uint32_t *)(ctx->csr_mm + off) = val;
        return;
    }
}

static int run_soc_probe(struct bridge_ctx *ctx) {
    uint32_t orig = bus_read32(ctx, CSR_CTRL_SCRATCH_OFF);
    uint32_t magic = 0x53455431u; /* 'SET1' */
    bus_write32(ctx, CSR_CTRL_SCRATCH_OFF, magic);
    __sync_synchronize();
    uint32_t got = bus_read32(ctx, CSR_CTRL_SCRATCH_OFF);
    bus_write32(ctx, CSR_CTRL_SCRATCH_OFF, orig);
    printf("[setun-bridge] ctrl_scratch = wrote 0x%08" PRIx32 ", read 0x%08" PRIx32 " (%s)\n",
           magic, got, (got == magic) ? "PASS" : "FAIL");
    if (got != magic) return -1;

    char ident[65];
    size_t n = 0;
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t ch = bus_read32(ctx, CSR_IDENT_MEM_OFF + 4u * i) & 0xFFu;
        if (ch == 0) break;
        ident[n++] = (char)ch;
    }
    ident[n] = '\0';
    printf("[setun-bridge] identifier   = \"%s\"\n", ident);

    uint32_t info = bus_read32(ctx, CSR_ACCEL_INFO_OFF);
    uint32_t cfg  = bus_read32(ctx, CSR_ACCEL_CFG_OFF);
    uint32_t st   = bus_read32(ctx, CSR_ACCEL_STATUS_OFF);
    printf("[setun-bridge] accel.info   = 0x%08" PRIx32 " (lanes=%" PRIu32 " group_size=%" PRIu32 " beat_bits=%" PRIu32 ")\n",
           info, info & 0xFFu, (info >> 8) & 0xFFFu, (info >> 20) & 0xFFFu);
    printf("[setun-bridge] accel.cfg    = 0x%08" PRIx32 ", accel.status = 0x%08" PRIx32 "\n", cfg, st);

    uint32_t r0 = bus_read32(ctx, SOC_RAM_BASE);
    bus_write32(ctx, SOC_RAM_BASE, 0xCAFE5E70u);
    __sync_synchronize();
    uint32_t rg = bus_read32(ctx, SOC_RAM_BASE);
    bus_write32(ctx, SOC_RAM_BASE, r0);
    printf("[setun-bridge] ddr_window   = phys 0x%08x..0x%08x -> SoC 0x%08x (%s)\n",
           DE10_RAM_PHYS_BASE, DE10_RAM_PHYS_BASE + ctx->ram_size - 1u, SOC_RAM_BASE,
           (rg == 0xCAFE5E70u) ? "PASS" : "FAIL");
    return (rg == 0xCAFE5E70u) ? 0 : -1;
}

static int recv_exact(int fd, uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = recv(fd, buf + off, n - off, 0);
        if (r == 0) return 0; /* clean EOF */
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)r;
    }
    return 1;
}

static int send_exact(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = send(fd, buf + off, n - off, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static void handle_client(struct bridge_ctx *ctx, int cfd) {
    uint8_t hdr[12];
    uint8_t body[4096];
    uint8_t reply[2048];

    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    for (;;) {
        int rc = recv_exact(cfd, hdr, 12);
        if (rc <= 0) break;
        if (hdr[0] != 0x4Eu || hdr[1] != 0x6Fu) {
            fprintf(stderr, "[setun-bridge] Bad Etherbone magic 0x%02x%02x\n", hdr[0], hdr[1]);
            break;
        }
        uint8_t wcount = hdr[10];
        uint8_t rcount = hdr[11];

        if (wcount > 0) {
            size_t wbytes = 4u + 4u * (size_t)wcount;
            if (recv_exact(cfd, body, wbytes) != 1) break;
            uint32_t base_addr = be32_read(body);
            for (uint32_t i = 0; i < wcount; i++) {
                uint32_t w = be32_read(body + 4u + 4u * i);
                bus_write32(ctx, base_addr + 4u * i, w);
            }
            __sync_synchronize();
        }

        if (rcount > 0) {
            size_t rbytes = 4u + 4u * (size_t)rcount;
            if (recv_exact(cfd, body, rbytes) != 1) break;
            uint32_t ret_addr = be32_read(body);

            memset(reply, 0, 12);
            reply[0] = 0x4Eu;
            reply[1] = 0x6Fu;
            reply[2] = 0x10u;
            reply[3] = 0x44u;
            reply[9] = 0x0Fu;
            reply[10] = rcount;
            reply[11] = 0;
            be32_write(reply + 12, ret_addr);
            for (uint32_t i = 0; i < rcount; i++) {
                uint32_t raddr = be32_read(body + 4u + 4u * i);
                uint32_t val = bus_read32(ctx, raddr);
                be32_write(reply + 16u + 4u * i, val);
            }
            if (send_exact(cfd, reply, 16u + 4u * (size_t)rcount) != 0) break;
        }
    }
}

int main(int argc, char **argv) {
    int do_probe_only = 0;
    int mock_mode = 0;
    int port = 1234;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--probe") == 0) {
            do_probe_only = 1;
        } else if (strcmp(argv[i], "--mock") == 0) {
            mock_mode = 1;
        } else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            port = atoi(argv[i]);
        }
    }

    struct bridge_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.csr_size = DE10_CSR_SIZE;
    ctx.ram_size = mock_mode ? 0x00400000u : DE10_RAM_SIZE;
    ctx.mock_mode = mock_mode;

    if (mock_mode) {
        ctx.mem_fd = -1;
        ctx.csr_mm = (volatile uint8_t *)calloc(1, ctx.csr_size);
        ctx.ram_mm = (volatile uint8_t *)calloc(1, ctx.ram_size);
        const char *id = "Setun DE10-Nano SoC";
        for (size_t i = 0; id[i]; i++) {
            *(volatile uint32_t *)(ctx.csr_mm + CSR_IDENT_MEM_OFF + 4u * i) = (uint8_t)id[i];
        }
        *(volatile uint32_t *)(ctx.csr_mm + CSR_ACCEL_INFO_OFF) = (256u << 20) | (128u << 8) | 64u;
    } else {
        ctx.mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (ctx.mem_fd < 0) {
            perror("[setun-bridge] open /dev/mem");
            return 1;
        }
        if (check_and_enable_hps_bridges(ctx.mem_fd) != 0) {
            close(ctx.mem_fd);
            return 1;
        }
        void *c_map = mmap(NULL, ctx.csr_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           ctx.mem_fd, (off_t)DE10_CSR_PHYS_BASE);
        if (c_map == MAP_FAILED) {
            perror("[setun-bridge] mmap CSR 0xFF200000");
            close(ctx.mem_fd);
            return 1;
        }
        void *r_map = mmap(NULL, ctx.ram_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           ctx.mem_fd, (off_t)DE10_RAM_PHYS_BASE);
        if (r_map == MAP_FAILED) {
            perror("[setun-bridge] mmap DDR 0x20000000");
            munmap(c_map, ctx.csr_size);
            close(ctx.mem_fd);
            return 1;
        }
        ctx.csr_mm = (volatile uint8_t *)c_map;
        ctx.ram_mm = (volatile uint8_t *)r_map;
    }

    if (run_soc_probe(&ctx) != 0) {
        fprintf(stderr, "[setun-bridge] SoC probe failed.\n");
        return 1;
    }
    if (do_probe_only) {
        return 0;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("[setun-bridge] socket");
        return 1;
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_ANY);
    sin.sin_port = htons((uint16_t)port);

    if (bind(sfd, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        perror("[setun-bridge] bind");
        return 1;
    }
    if (listen(sfd, 4) != 0) {
        perror("[setun-bridge] listen");
        return 1;
    }
    printf("[setun-bridge] Listening on eb-tcp://0.0.0.0:%d ...\n", port);
    fflush(stdout);

    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("[setun-bridge] accept");
            break;
        }
        handle_client(&ctx, cfd);
        close(cfd);
    }
    return 0;
}
