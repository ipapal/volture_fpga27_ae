#include "graph_ubench_pktmerge4.h"

#ifndef UBENCH_PROFILE_COMPUTE_REPEAT
#define UBENCH_PROFILE_COMPUTE_REPEAT 1
#endif

#ifndef UBENCH_PROFILE_KERNEL_ID
#define UBENCH_PROFILE_KERNEL_ID UBENCH_SELECTED_KERNEL_ID
#endif

ubench_graph G;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(int argc, char **argv)
{
    const int32 rt_param = pack_ubench_rt_param(
        UBENCH_PROFILE_KERNEL_ID,
        UBENCH_PROFILE_COMPUTE_REPEAT
    );

    G.init();
    for (int col = 0; col < UBENCH_NUM_COLUMNS; ++col) {
        for (int row = 0; row < UBENCH_COLUMN_HEIGHT; ++row) {
            G.update(G.ubench_rt_param_gmio[col][row], rt_param);
        }
    }
    G.run(NITERATIONS);
    G.end();

    return 0;
}
#endif
