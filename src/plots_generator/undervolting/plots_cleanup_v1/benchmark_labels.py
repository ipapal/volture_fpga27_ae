"""Custom benchmark labels for cleanup plots."""

from __future__ import annotations


# BENCHMARK_LEGEND_LABELS = {
#     "long_memory_00_i16_copy_1i1o": "long_memory_00_i16_copy_1i1o",
#     "long_memory_01_i16_store4_1i1o": "long_memory_01_i16_store4_1i1o",
#     "long_memory_02_i16_load_store4_2i1o": "long_memory_02_i16_load_store4_2i1o",
#     "long_memory_03_i16_copy4_1i1o": "long_memory_03_i16_copy4_1i1o",
#     "long_memory_06_i16_addr_update8_1i1o": "long_memory_06_i16_addr_update8_1i1o",
#     "long_scalar_00_i32_add_2i1o": "long_scalar_00_i32_add_2i1o",
#     "long_scalar_01_i32_sub_2i1o": "long_scalar_01_i32_sub_2i1o",
#     "long_scalar_02_i32_mul_2i1o": "long_scalar_02_i32_mul_2i1o",
#     "long_scalar_03_u32_xor_2i1o": "long_scalar_03_u32_xor_2i1o",
#     "long_scalar_04_u32_shift_2i1o": "long_scalar_04_u32_shift_2i1o",
#     "long_scalar_05_i32_cmp_select_2i1o": "long_scalar_05_i32_cmp_select_2i1o",
#     "long_vector_00_i16_add32_2i1o": "long_vector_00_i16_add32_2i1o",
#     "long_vector_01_i16_sub32_2i1o": "long_vector_01_i16_sub32_2i1o",
#     "long_vector_02_i16_mul16_2i1o": "long_vector_02_i16_mul16_2i1o",
#     "long_vector_03_i16_mac16_gemmstyle_2i1o": "long_vector_03_i16_mac16_gemmstyle_2i1o",
#     "long_vector_04_i16_msc16_gemmstyle_2i1o": "long_vector_04_i16_msc16_gemmstyle_2i1o",
#     "long_vector_05_i16_cmp_select_2i1o": "long_vector_05_i16_cmp_select_2i1o",
#     "long_vector_06_i16_mac16_pure_2i1o": "long_vector_06_i16_mac16_pure_2i1o",
#     "long_vector_07_i16_add_sub_cancel_2i1o": "long_vector_07_i16_add_sub_cancel_2i1o",
#     "long_vector_08_i16_mac_msc_cancel_2i1o": "long_vector_08_i16_mac_msc_cancel_2i1o",
#     "long_vector_09_i16_mac_msc_gemmstyle_cancel_2i1o": "long_vector_09_i16_mac_msc_gemmstyle_cancel_2i1o",
# }

# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# WORKING
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------- #
# BENCHMARK_LEGEND_LABELS = {
#     "long_memory_01_i16_store4_long_1i1o":              "agu_i16_store4_long_1i1o",
#     "long_memory_02_i16_load_store4_long_1i1o":         "agu_i16_load_store4_long_1i1o",
#     "long_memory_04_i16_agu_stride_walk_1i1o":          "agu_i16_stride_walk_1i1o",
#     "long_memory_06_i16_addr_update8_long_1i1o":        "agu_i16_addr_update8_long_1i1o",
#     "long_memory_07_i16_agu_update8_traffic_long_1i1o": "agu_i16_update8_traffic_long_1i1o",
#     "long_scalar_00_i32_add_long_2i1o":                 "su_i32_add_long_2i1o",
#     "long_scalar_01_i32_sub_long_2i1o":                 "su_i32_sub_long_2i1o",
#     "long_scalar_02_i32_mul_long_2i1o":                 "su_i32_mul_long_2i1o",
#     "long_scalar_03_u32_xor_long_2i1o":                 "su_u32_xor_long_2i1o",
#     "long_scalar_04_u32_shift_long_2i1o":               "su_u32_shift_arith_long_2i1o",
#     "long_scalar_05_i32_cmp_select_long_2i1o":          "su_i32_cmp_select_long_2i1o",
#     "long_scalar_06_u32_shift_logical_long_2i1o":       "su_u32_shift_logic_long_2i1o",
#     "long_vector_00_i16_add32_long_2i1o":               "vu_i16_add32_long_2i1o",
#     "long_vector_01_i16_sub32_long_2i1o":               "vu_i16_sub32_long_2i1o",
#     "long_vector_02_i16_mul16_long_2i1o":               "vu_i16_mul16_long_2i1o",
#     "long_vector_03_i16_mac16_gemmstyle_long_2i1o":     "vu_i16_mac16_long_2i1o",
#     "long_vector_04_i16_msc16_gemmstyle_long_2i1o":     "vu_i16_msc16_long_2i1o",
#     "long_vector_05_i16_cmp_select_long_2i1o":          "vu_i16_cmp_select_long_2i1o",
#     "long_vector_06_i16_mac16_pure_long_2i1o":          "vu_i16_mac16_pure_long_2i1o",
#     "long_vector_07_i16_reduce_long_2i1o":              "vu_i16_reduce_long_2i1o",
#     "long_vector_08_i16_abs_long_1i1o":                 "vu_i16_abs_long_1i1o",
#     "long_vector_09_i16_shuffle_mix_long_2i1o":         "vu_i16_shuffle_mix_long_2i1o",
# }



BENCHMARK_LEGEND_LABELS = {
    "long_memory_01_i16_store4_long_1i1o":              "agu_st",
    "long_memory_02_i16_load_store4_long_1i1o":         "agu_ld_st",
    "long_memory_04_i16_agu_stride_walk_1i1o":          "agu_stride",
    "long_memory_06_i16_addr_update8_long_1i1o":        "agu_addr_upd",
    "long_memory_07_i16_agu_update8_traffic_long_1i1o": "agu_traffic",
    "long_scalar_00_i32_add_long_2i1o":                 "su_add",
    "long_scalar_01_i32_sub_long_2i1o":                 "su_sub",
    "long_scalar_02_i32_mul_long_2i1o":                 "su_mul",
    "long_scalar_03_u32_xor_long_2i1o":                 "su_xor",
    "long_scalar_04_u32_shift_long_2i1o":               "su_rot",
    "long_scalar_05_i32_cmp_select_long_2i1o":          "su_cmp_sel",
    "long_scalar_06_u32_shift_logical_long_2i1o":       "su_shift",
    "long_vector_00_i16_add32_long_2i1o":               "vu_add32",
    "long_vector_01_i16_sub32_long_2i1o":               "vu_sub32",
    "long_vector_02_i16_mul16_long_2i1o":               "vu_mul16",
    "long_vector_03_i16_mac16_gemmstyle_long_2i1o":     "vu_mac16_0",
    "long_vector_04_i16_msc16_gemmstyle_long_2i1o":     "vu_msc16",
    "long_vector_05_i16_cmp_select_long_2i1o":          "vu_cmp_sel",
    "long_vector_06_i16_mac16_pure_long_2i1o":          "vu_mac16_1",
    "long_vector_07_i16_reduce_long_2i1o":              "vu_red",
    "long_vector_08_i16_abs_long_1i1o":                 "vu_abs",
    "long_vector_09_i16_shuffle_mix_long_2i1o":         "vu_shuffle",
    "fp32_v6_long_memory_01_f32_store4_long_1i1o":              "agu_st",
    "fp32_v6_long_memory_02_f32_load_store4_long_2i1o":         "agu_ld_st",
    "fp32_v6_long_memory_04_f32_agu_stride_walk_1i1o":          "agu_stride",
    "fp32_v6_long_memory_06_f32_addr_update8_long_1i1o":        "agu_addr_upd",
    "fp32_v6_long_memory_07_f32_agu_update8_traffic_long_1i1o": "agu_traffic",
    "fp32_v6_long_scalar_00_f32_add_long_2i1o":                 "su_add",
    "fp32_v6_long_scalar_01_f32_sub_long_2i1o":                 "su_sub",
    "fp32_v6_long_scalar_02_f32_mul_long_2i1o":                 "su_mul_0",
    "fp32_v6_long_scalar_03_f32_add_sub_long_2i1o":             "su_add_sub",
    "fp32_v6_long_scalar_04_f32_mul_long_2i1o":                 "su_mul_1",
    "fp32_v6_long_scalar_05_f32_cmp_select_long_2i1o":          "su_cmp_sel",
    "fp32_v6_long_scalar_06_f32_scale_pow2_long_2i1o":          "su_scale_pow2",
    "fp32_v6_long_vector_00_f32_add8_long_2i1o":                "vu_add8",
    "fp32_v6_long_vector_01_f32_sub8_long_2i1o":                "vu_sub8",
    "fp32_v6_long_vector_02_f32_mul8_long_2i1o":                "vu_mul8",
    "fp32_v6_long_vector_03_f32_mac8_gemmstyle_long_2i1o":      "vu_mac8_0",
    "fp32_v6_long_vector_04_f32_msc8_gemmstyle_long_2i1o":      "vu_msc8",
    "fp32_v6_long_vector_05_f32_cmp_select_long_2i1o":          "vu_cmp_sel",
    "fp32_v6_long_vector_06_f32_mac8_pure_long_2i1o":           "vu_mac8_1",
    "fp32_v6_long_vector_07_f32_reduce_long_2i1o":              "vu_red",
    "fp32_v6_long_vector_08_f32_abs_long_1i1o":                 "vu_abs",
    "fp32_v6_long_vector_09_f32_shuffle_mix_long_2i1o":         "vu_shuffle",
}



# Previous cleanup-v1 labels for the 20260705/20260706 campaigns.
# BENCHMARK_LEGEND_LABELS = {
#     "long_memory_00_i16_copy_1i1o": "agu_i16_copy_1i1o",
#     "long_memory_01_i16_store4_1i1o": "agu_i16_store4_1i1o",
#     "long_memory_02_i16_load_store4_2i1o": "agu_i16_load_store4_2i1o",
#     "long_memory_03_i16_copy4_1i1o": "agu_i16_copy4_1i1o",
#     "long_memory_06_i16_addr_update8_1i1o": "agu_i16_addr_update8_1i1o",
#     "long_scalar_00_i32_add_2i1o": "su_i32_add_2i1o",
#     "long_scalar_01_i32_sub_2i1o": "su_i32_sub_2i1o",
#     "long_scalar_02_i32_mul_2i1o": "su_i32_mul_2i1o",
#     "long_scalar_03_u32_xor_2i1o": "su_u32_xor_2i1o",
#     "long_scalar_04_u32_shift_2i1o": "su_u32_shift_2i1o",
#     "long_scalar_05_i32_cmp_select_2i1o": "su_i32_cmp_select_2i1o",
#     "long_vector_00_i16_add32_2i1o": "vu_i16_add32_2i1o",
#     "long_vector_01_i16_sub32_2i1o": "vu_i16_sub32_2i1o",
#     "long_vector_02_i16_mul16_2i1o": "vu_i16_mul16_2i1o",
#     "long_vector_03_i16_mac16_gemmstyle_2i1o": "vu_i16_mac16_2i1o",
#     "long_vector_04_i16_msc16_gemmstyle_2i1o": "vu_i16_msc16_2i1o",
#     "long_vector_05_i16_cmp_select_2i1o": "vu_i16_cmp_select_2i1o",
#     "long_vector_06_i16_mac16_pure_2i1o": "vu_i16_mac16_pure_2i1o",
#     "long_vector_07_i16_add_sub_cancel_2i1o": "vu_i16_add_sub_2i1o",
#     "long_vector_08_i16_mac_msc_cancel_2i1o": "vu_i16_mac_msc_2i1o",
#     "long_vector_09_i16_mac_msc_gemmstyle_cancel_2i1o": "vu_i16_mac_msc_2_2i1o",
#     "fp32_long_memory_00_f32_copy_1i1o": "agu_f32_copy_1i1o",
#     "fp32_long_memory_02_f32_load_store4_2i1o": "agu_f32_load_store4_2i1o",
#     "fp32_long_memory_03_f32_copy4_1i1o": "agu_f32_copy4_1i1o",
#     "fp32_long_memory_06_f32_addr_update8_1i1o": "agu_f32_addr_update8_1i1o",
#     "fp32_long_scalar_00_f32_add_2i1o": "su_f32_add_2i1o",
#     "fp32_long_scalar_01_f32_sub_2i1o": "su_f32_sub_2i1o",
#     "fp32_long_scalar_02_f32_mul_2i1o": "su_f32_mul_2i1o",
#     "fp32_long_scalar_03_f32_xor_2i1o": "su_f32_xor_2i1o",
#     "fp32_long_scalar_04_f32_shift_2i1o": "su_f32_shift_2i1o",
#     "fp32_long_scalar_05_f32_cmp_select_2i1o": "su_f32_cmp_select_2i1o",
#     "fp32_long_vector_00_f32_add8_2i1o": "vu_f32_add8_2i1o",
#     "fp32_long_vector_01_f32_sub8_2i1o": "vu_f32_sub8_2i1o",
#     "fp32_long_vector_02_f32_mul8_2i1o": "vu_f32_mul8_2i1o",
#     "fp32_long_vector_03_f32_mac8_gemmstyle_2i1o": "vu_f32_mac8_2i1o",
#     "fp32_long_vector_04_f32_msc8_gemmstyle_2i1o": "vu_f32_msc8_2i1o",
#     "fp32_long_vector_06_f32_mac8_pure_2i1o": "vu_f32_mac8_pure_2i1o",
#     "fp32_long_vector_07_f32_add_sub_cancel_2i1o": "vu_f32_add_sub_2i1o",
#     "fp32_long_vector_08_f32_mac_msc_cancel_2i1o": "vu_f32_mac_msc_2i1o",
#     "fp32_long_vector_09_f32_mac_msc_gemmstyle_cancel_2i1o": "vu_f32_mac_msc_2_2i1o",
#     "fp32_long_vector_10_f32_add8_pure_2i1o": "vu_f32_add8_pure_2i1o",
#     "fp32_long_vector_11_f32_sub8_pure_2i1o": "vu_f32_sub8_pure_2i1o",
# }


BENCHMARK_GROUP_PALETTES = {
    "agu": "Blues",
    "su": "Greens",
    "vu": "Reds",
}

BENCHMARK_GROUP_MARKERS = {
    "agu": "o",
    "su": "D",
    "vu": "s",
    "other": "x",
}

BENCHMARK_GROUP_LINESTYLES = {
    # "agu": "--",
    # "su": ":",
    # "vu": "-",
    # "other": "-.",
    
    "agu": "-",
    "su": "-",
    "vu": "-",
    "other": "-.",
}

DATATYPE_COLORS = {
    "int16": "#559BE6",
    "fp32": "#18F5C5",
}

VOLTAGE_REGION_HATCHES = {
    "Crash": "///////",
    "Critical": "\\\\\\\\\\\\",
    "Operating": "...",
}


def benchmark_legend_label(benchmark: str) -> str:
    return BENCHMARK_LEGEND_LABELS.get(benchmark, benchmark)


def benchmark_group(benchmark: str) -> str:
    label = benchmark_legend_label(benchmark)
    if label.startswith("agu_"):
        return "agu"
    if label.startswith("su_"):
        return "su"
    if label.startswith("vu_"):
        return "vu"
    return "other"


def benchmark_marker(benchmark: str) -> str:
    return BENCHMARK_GROUP_MARKERS[benchmark_group(benchmark)]


def benchmark_color_palette(benchmarks: list[str]) -> dict[str, object]:
    import seaborn as sns

    colors: dict[str, object] = {}
    for group, palette_name in BENCHMARK_GROUP_PALETTES.items():
        group_benchmarks = [benchmark for benchmark in benchmarks if benchmark_group(benchmark) == group]
        if not group_benchmarks:
            continue
        palette = sns.color_palette(palette_name, n_colors=len(group_benchmarks) + 2)[2:]
        colors.update(dict(zip(group_benchmarks, palette)))

    other_benchmarks = [benchmark for benchmark in benchmarks if benchmark not in colors]
    if other_benchmarks:
        palette = sns.color_palette("Greys", n_colors=len(other_benchmarks) + 2)[2:]
        colors.update(dict(zip(other_benchmarks, palette)))
    return colors
