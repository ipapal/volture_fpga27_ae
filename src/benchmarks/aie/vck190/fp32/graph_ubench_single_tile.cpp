#include "graph_ubench_single_tile.h"

#ifndef UBENCH_PROFILE_COMPUTE_REPEAT
#define UBENCH_PROFILE_COMPUTE_REPEAT 1
#endif

#ifndef NITERATIONS
#define NITERATIONS 1
#endif

ubench_fp32_single_tile_graph G;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(int argc, char **argv)
{
    const int32 rt_param = pack_ubench_vector_rt_param(
        UBENCH_VECTOR_KERNEL_GEMM_SINGLE,
        UBENCH_PROFILE_COMPUTE_REPEAT
    );

    G.init();
    G.update(G.ubench_rt_param_gmio, rt_param);
    G.run(NITERATIONS);
    G.end();

    return 0;
}
#endif
