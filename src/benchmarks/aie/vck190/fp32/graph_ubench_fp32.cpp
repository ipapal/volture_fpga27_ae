#include "graph_ubench_fp32.h"

#ifndef UBENCH_PROFILE_KERNEL_ID
#define UBENCH_PROFILE_KERNEL_ID UBENCH_VECTOR_KERNEL_GEMM_SINGLE
#endif

#ifndef UBENCH_PROFILE_COMPUTE_REPEAT
#define UBENCH_PROFILE_COMPUTE_REPEAT 1
#endif

#ifndef NITERATIONS
#define NITERATIONS 1
#endif

ubench_fp32_graph G;

#if defined(__AIESIM__) || defined(__X86SIM__)
   int main(int argc, char ** argv)
   {
      const int32 rt_param = pack_ubench_vector_rt_param(
         UBENCH_PROFILE_KERNEL_ID,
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
