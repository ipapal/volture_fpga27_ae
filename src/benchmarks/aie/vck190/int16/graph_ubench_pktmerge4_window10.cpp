#include "graph_ubench_pktmerge4_window10.h"

#ifndef UBENCH_PROFILE_COMPUTE_REPEAT
#define UBENCH_PROFILE_COMPUTE_REPEAT 1
#endif

ubench_graph G;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(int argc, char **argv)
{
    const int32 rt_param = pack_ubench_rt_param(
        UBENCH_KERNEL_VADD_INDEPENDENT,
        UBENCH_PROFILE_COMPUTE_REPEAT
    );

    G.init();
    for (int col = 0; col < UBENCH_NUM_COLUMNS; col++) {
        for (int row = 0; row < UBENCH_COLUMN_HEIGHT; row++) {
            G.update(G.ubench_rt_param_gmio[col][row], rt_param);
        }
    }
    G.run(NITERATIONS);
    G.end();

    return 0;
}
#endif
