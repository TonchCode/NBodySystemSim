// membench.cu - memory latency and bandwidth microbenchmarks for the course GPU (RTX 4080 SUPER, sm_89).
// Added 2026-12-21 to replace borrowed RTX 4090 latencies and the "theoretical, not measured"
// bandwidth figures in docs/final/02 and 05.
//
// Latency: single-thread pointer chase over a random cyclic permutation of 128 B lines, so every
// load depends on the previous one and no prefetcher can help. Timed in SM cycles with clock64()
// and in ns with cudaEvents over the same hops.
//   L1     : default global load (ld.global, cached in L1 on sm_89), 16 KB footprint
//   shared : chase inside a 16 KB shared-memory array
//   L2     : __ldcg (cache in L2 only, skip L1), 8 MB footprint
//   DRAM   : __ldcg, 256 MB and 1 GB footprints (4x and 16x the 64 MB L2). Each repeat continues
//            the chain where the last one stopped and covers > 64 MB of new lines, so it cannot hit
//            L2 (a first version restarted at 0 each repeat and measured L2 - fixed 2026-12-21).
//            The 1 GB case also pays TLB misses; the 256 MB case far fewer.
// Bandwidth: grid-stride float4 kernels over large buffers, median of repeats.
//   DRAM read, DRAM copy (read+write counted), L2-resident read (32 MB footprint)
//   PCIe: cudaMemcpy pinned host <-> device, 256 MB, each direction
//
// Build: tools\microbench\build_membench.bat   Run: build\membench.exe
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cstring>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)

static const int LINE = 128;                 // bytes per hop
static const int IDX_PER_LINE = LINE / 4;    // uint32 indices per line

// ---------- latency kernels ----------
__global__ void chase_l1(const uint32_t* __restrict__ a, uint32_t start, int hops, long long* cyc, uint32_t* sink) {
    uint32_t p = start;
    #pragma unroll 8
    for (int i = 0; i < hops; ++i) p = a[p];                 // warm pass fills L1
    long long t0 = clock64();
    #pragma unroll 8
    for (int i = 0; i < hops; ++i) p = a[p];
    long long t1 = clock64();
    *cyc = t1 - t0; *sink = p;
}
__global__ void chase_cg(const uint32_t* __restrict__ a, uint32_t start, int hops, int warm, long long* cyc, uint32_t* sink) {
    uint32_t p = start;
    for (int i = 0; i < warm; ++i) p = __ldcg(a + p);        // warm pass fills L2 (if it fits)
    long long t0 = clock64();
    #pragma unroll 8
    for (int i = 0; i < hops; ++i) p = __ldcg(a + p);
    long long t1 = clock64();
    *cyc = t1 - t0; *sink = p;
}
__global__ void chase_shared(const uint32_t* __restrict__ src, int n, int hops, long long* cyc, uint32_t* sink) {
    extern __shared__ uint32_t s[];
    for (int i = 0; i < n; ++i) s[i] = src[i];
    __syncthreads();
    uint32_t p = 0;
    long long t0 = clock64();
    #pragma unroll 8
    for (int i = 0; i < hops; ++i) p = s[p];
    long long t1 = clock64();
    *cyc = t1 - t0; *sink = p;
}

// ---------- bandwidth kernels ----------
__global__ void bw_read(const float4* __restrict__ a, size_t n, float* out) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float4 v = __ldcg(a + i); acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1.2345f) *out = acc;                          // never true; keeps the loads alive
}
__global__ void bw_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __ldcg(a + i);
}

// Random cyclic permutation over `lines` cache lines; each hop jumps to the first index of a line.
static std::vector<uint32_t> make_chain(size_t lines, uint32_t seed) {
    std::vector<uint32_t> order(lines);
    for (size_t i = 0; i < lines; ++i) order[i] = (uint32_t)i;
    std::mt19937 rng(seed);
    std::shuffle(order.begin() + 1, order.end(), rng);
    std::vector<uint32_t> a(lines * IDX_PER_LINE, 0);
    for (size_t i = 0; i < lines; ++i)
        a[(size_t)order[i] * IDX_PER_LINE] = order[(i + 1) % lines] * IDX_PER_LINE;
    return a;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    int clk_khz = 0; cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
    std::printf("device: %s, cc %d.%d, %d SMs, L2 %d MB, max SM clock %.0f MHz\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 20, clk_khz / 1000.0);

    long long* d_cyc; uint32_t* d_sink; float* d_out;
    CK(cudaMalloc(&d_cyc, sizeof(long long))); CK(cudaMalloc(&d_sink, 4)); CK(cudaMalloc(&d_out, 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int REPS = 5;

    // ---------- latency ----------
    std::printf("\n== latency (single-thread dependent pointer chase, 128 B lines, median of %d) ==\n", REPS);
    std::printf("level   footprint      hops   cycles/hop   ns/hop   (cycles/ns = effective GHz)\n");
    struct Case { const char* name; size_t bytes; int mode; int hops; };   // mode 0 L1, 1 L2/DRAM (cg), 2 shared
    Case cases[] = {
        {"L1",     16u << 10,  0, 1 << 20},
        {"shared", 16u << 10,  2, 1 << 20},
        {"L2",     8u << 20,   1, 1 << 19},
        {"DRAM256", 256u << 20, 1, 1 << 21},
    {"DRAM1G", 1u << 30,   1, 1 << 21},
    };
    for (const Case& c : cases) {
        size_t lines = c.bytes / LINE;
        std::vector<uint32_t> h = make_chain(lines, 12345u);
        uint32_t* d_a; CK(cudaMalloc(&d_a, h.size() * 4));
        CK(cudaMemcpy(d_a, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        std::vector<double> cyc, ns;
        uint32_t start = 0;
        for (int r = 0; r < REPS + 1; ++r) {
            CK(cudaEventRecord(e0));
            if (c.mode == 0) chase_l1<<<1, 1>>>(d_a, 0, c.hops, d_cyc, d_sink);
            else if (c.mode == 1) chase_cg<<<1, 1>>>(d_a, start, c.hops, c.bytes <= (32u << 20) ? (int)lines * 2 : 0, d_cyc, d_sink);
            else chase_shared<<<1, 1, (int)(h.size() * 4)>>>(d_a, (int)h.size(), c.hops, d_cyc, d_sink);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
            long long hc; CK(cudaMemcpy(&hc, d_cyc, sizeof hc, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&start, d_sink, 4, cudaMemcpyDeviceToHost));   // next repeat continues the chain
            if (c.bytes <= (32u << 20) || c.mode != 1) start = 0;       // cache cases re-walk the warm set
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r == 0) continue;                              // first launch = warm-up
            cyc.push_back((double)hc / c.hops);
            // event time covers warm pass too for L1/L2; derive ns from cycles and the measured clock below
            ns.push_back(ms);
        }
        double cph = median(cyc);
        std::printf("%-7s %8zu KB  %8d   %9.1f\n", c.name, c.bytes >> 10, c.hops, cph);
        CK(cudaFree(d_a));
    }
    // effective SM clock under a long single-thread loop: time a pure DRAM chase without warm pass
    {
        size_t lines = (1u << 30) / LINE; std::vector<uint32_t> h = make_chain(lines, 777u);
        uint32_t* d_a; CK(cudaMalloc(&d_a, h.size() * 4));
        CK(cudaMemcpy(d_a, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        std::vector<double> ghz, nsph; int hops = 1 << 20; uint32_t cstart = 0;
        for (int r = 0; r < REPS + 1; ++r) {
            CK(cudaEventRecord(e0)); chase_cg<<<1, 1>>>(d_a, cstart, hops, 0, d_cyc, d_sink);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            long long hc; CK(cudaMemcpy(&hc, d_cyc, sizeof hc, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&cstart, d_sink, 4, cudaMemcpyDeviceToHost));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r == 0) continue;
            ghz.push_back(hc / (ms * 1e6)); nsph.push_back(ms * 1e6 / hops);
        }
        std::printf("clock check: DRAM chase %.1f ns/hop by events; SM clock during chase ~%.2f GHz\n", median(nsph), median(ghz));
        CK(cudaFree(d_a));
    }

    // ---------- bandwidth ----------
    std::printf("\n== bandwidth (grid-stride float4, median of 20) ==\n");
    int blocks = prop.multiProcessorCount * 8, threads = 256;
    auto run_bw = [&](const char* name, size_t bytes, bool copy) {
        size_t n = bytes / sizeof(float4);
        float4 *a, *b = nullptr; CK(cudaMalloc(&a, bytes)); CK(cudaMemset(a, 0, bytes));
        if (copy) { CK(cudaMalloc(&b, bytes)); }
        int inner = bytes < (64u << 20) ? 50 : 1;          // L2 case: loop many passes per timing
        std::vector<double> gbs;
        for (int r = 0; r < 21; ++r) {
            CK(cudaEventRecord(e0));
            for (int k = 0; k < inner; ++k) {
                if (copy) bw_copy<<<blocks, threads>>>(a, b, n); else bw_read<<<blocks, threads>>>(a, n, d_out);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r == 0) continue;
            double moved = (double)bytes * inner * (copy ? 2 : 1);
            gbs.push_back(moved / (ms * 1e6));
        }
        std::printf("%-28s %7.1f GB/s   (min %.1f, max %.1f)\n", name, median(gbs),
                    *std::min_element(gbs.begin(), gbs.end()), *std::max_element(gbs.begin(), gbs.end()));
        CK(cudaFree(a)); if (b) CK(cudaFree(b));
    };
    run_bw("DRAM read, 1 GB", 1u << 30, false);
    run_bw("DRAM copy, 1 GB (R+W)", 1u << 30, true);
    run_bw("L2-resident read, 32 MB", 32u << 20, false);

    // PCIe, pinned
    {
        size_t bytes = 256u << 20; void* h; void* d;
        CK(cudaMallocHost(&h, bytes)); CK(cudaMalloc(&d, bytes)); std::memset(h, 1, bytes);
        for (int dir = 0; dir < 2; ++dir) {
            std::vector<double> gbs;
            for (int r = 0; r < 11; ++r) {
                CK(cudaEventRecord(e0));
                if (dir == 0) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
                else CK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r == 0) continue;
                gbs.push_back(bytes / (ms * 1e6));
            }
            std::printf("%-28s %7.1f GB/s   (min %.1f, max %.1f)\n", dir == 0 ? "PCIe H2D pinned, 256 MB" : "PCIe D2H pinned, 256 MB",
                        median(gbs), *std::min_element(gbs.begin(), gbs.end()), *std::max_element(gbs.begin(), gbs.end()));
        }
        CK(cudaFreeHost(h)); CK(cudaFree(d));
    }
    return 0;
}
