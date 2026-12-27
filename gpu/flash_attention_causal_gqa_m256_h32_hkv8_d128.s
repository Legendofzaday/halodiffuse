.text
.globl flash_attention_causal_gqa_m256_h32_hkv8_d128
.p2align 8
flash_attention_causal_gqa_m256_h32_hkv8_d128:
	v_and_b32_e32 v153, 15, v0
	v_lshrrev_b32_e32 v106, 4, v0
	v_readfirstlane_b32 s6, v0
	s_mul_i32 s8, s4, 0x30000
	s_lshl_b32 s9, s5, 10
	s_lshr_b32 s6, s6, 5
	s_add_u32 s8, s8, s9
	s_add_u32 s8, s0, s8
	s_addc_u32 s9, s1, 0
	s_add_u32 s10, s8, 0x18000
	s_addc_u32 s11, s9, 0
	v_mul_u32_u24_e32 v155, 0x300, v106
	v_mul_u32_u24_e32 v154, 0x110, v153
	v_mul_u32_u24_e32 v67, 0x110, v106
	v_or_b32_e32 v155, v155, v153
	v_lshl_add_u32 v67, v153, 4, v67
	v_lshlrev_b32_e32 v155, 4, v155
	s_mov_b32 s12, 0
.LBB0_2:
	s_clause 0x1
	global_load_b128 v[73:76], v155, s[8:9]
	global_load_b128 v[77:80], v155, s[10:11]
	s_waitcnt vmcnt(1)
	v_pk_mul_f16 v73, 0x3015, v73 op_sel_hi:[0,1]
	v_pk_mul_f16 v74, 0x3015, v74 op_sel_hi:[0,1]
	v_pk_mul_f16 v75, 0x3015, v75 op_sel_hi:[0,1]
	v_pk_mul_f16 v76, 0x3015, v76 op_sel_hi:[0,1]
	s_waitcnt vmcnt(0)
	v_pk_mul_f16 v77, 0x3015, v77 op_sel_hi:[0,1]
	v_pk_mul_f16 v78, 0x3015, v78 op_sel_hi:[0,1]
	v_pk_mul_f16 v79, 0x3015, v79 op_sel_hi:[0,1]
	v_pk_mul_f16 v80, 0x3015, v80 op_sel_hi:[0,1]
	ds_store_b128 v67, v[73:76]
	ds_store_b128 v67, v[77:80] offset:2176
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lg_u32 s12, s6
	s_cbranch_scc1 .LBB0_1
	ds_load_b128 v[1:4], v154
	ds_load_b128 v[5:8], v154 offset:16
	ds_load_b128 v[9:12], v154 offset:32
	ds_load_b128 v[13:16], v154 offset:48
	ds_load_b128 v[17:20], v154 offset:64
	ds_load_b128 v[21:24], v154 offset:80
	ds_load_b128 v[25:28], v154 offset:96
	ds_load_b128 v[29:32], v154 offset:112
	ds_load_b128 v[33:36], v154 offset:128
	ds_load_b128 v[37:40], v154 offset:144
	ds_load_b128 v[41:44], v154 offset:160
	ds_load_b128 v[45:48], v154 offset:176
	ds_load_b128 v[49:52], v154 offset:192
	ds_load_b128 v[53:56], v154 offset:208
	ds_load_b128 v[57:60], v154 offset:224
	ds_load_b128 v[61:64], v154 offset:240
	s_waitcnt lgkmcnt(0)
.LBB0_1:
	s_add_u32 s8, s8, 0x100
	s_addc_u32 s9, s9, 0
	s_add_u32 s10, s10, 0x100
	s_addc_u32 s11, s11, 0
	s_add_i32 s12, s12, 1
	s_barrier
	s_cmp_lt_u32 s12, 4
	s_cbranch_scc1 .LBB0_2
	s_lshl_b32 s8, s5, 8
	s_add_u32 s0, s0, s8
	s_addc_u32 s1, s1, 0
	s_add_u32 s16, s0, 0x2000
	s_addc_u32 s17, s1, 0
	s_add_u32 s18, s0, 0x1a000
	s_addc_u32 s19, s1, 0
	s_add_u32 s20, s0, 0x2800
	s_addc_u32 s21, s1, 0
	s_add_u32 s22, s0, 0x5800
	s_addc_u32 s23, s1, 0
	v_mul_u32_u24_e32 v159, 0x600, v106
	v_or_b32_e32 v159, v159, v153
	v_lshlrev_b32_e32 v159, 4, v159
	s_clause 0x1
	global_load_b128 v[163:166], v155, s[16:17]
	global_load_b128 v[167:170], v155, s[18:19]
	s_clause 0x1
	global_load_b128 v[171:174], v159, s[20:21]
	global_load_b128 v[175:178], v159, s[22:23]
	s_add_u32 s16, s16, 0x30000
	s_addc_u32 s17, s17, 0
	s_add_u32 s18, s18, 0x30000
	s_addc_u32 s19, s19, 0
	s_add_u32 s20, s20, 0x30000
	s_addc_u32 s21, s21, 0
	s_add_u32 s22, s22, 0x30000
	s_addc_u32 s23, s23, 0
	v_lshlrev_b32_e32 v130, 4, v153
	v_and_b32_e32 v131, 1, v153
	v_mad_u32_u24 v156, 0x220, v106, v130
	v_and_b32_e32 v132, 0xe0, v130
	v_xor_b32_e32 v133, 1, v131
	v_lshl_or_b32 v132, v131, 8, v132
	v_lshlrev_b32_e32 v134, 2, v131
	v_lshl_or_b32 v160, v131, 4, v132
	v_lshl_or_b32 v161, v133, 4, v132
	v_xor_b32_e32 v134, v106, v134
	v_lshl_or_b32 v134, v153, 6, v134
	v_lshlrev_b32_e32 v134, 2, v134
	v_add_nc_u32_e32 v162, 0x1100, v134
	v_bfe_u32 v0, v0, 4, 1
	v_cmp_eq_u32_e64 s7, 0, v0
	v_lshlrev_b32_e32 v130, 3, v0
	v_cmp_gt_u32_e64 s8, v130, v153
	v_cmp_lt_u32_e64 s9, v130, v153
	v_or_b32_e32 v131, 2, v130
	v_or_b32_e32 v132, 3, v130
	v_or_b32_e32 v133, 4, v130
	v_or_b32_e32 v134, 5, v130
	v_or_b32_e32 v135, 6, v130
	v_or_b32_e32 v136, 7, v130
	v_cmp_gt_u32_e64 s10, v131, v153
	v_cmp_gt_u32_e64 s11, v132, v153
	v_cmp_gt_u32_e64 s12, v133, v153
	v_cmp_gt_u32_e64 s13, v134, v153
	v_cmp_gt_u32_e64 s14, v135, v153
	v_cmp_gt_u32_e64 s15, v136, v153
	s_mov_b32 s24, 0x05040100
	s_mov_b32 s25, 0x07060302
	s_mov_b32 s26, 0x76543210
	s_mov_b32 s27, 0
	v_dual_mov_b32 v65, 0 :: v_dual_mov_b32 v66, 0
	v_dual_mov_b32 v67, 0 :: v_dual_mov_b32 v68, 0
	v_dual_mov_b32 v69, 0 :: v_dual_mov_b32 v70, 0
	v_dual_mov_b32 v71, 0 :: v_dual_mov_b32 v72, 0
	v_dual_mov_b32 v73, 0 :: v_dual_mov_b32 v74, 0
	v_dual_mov_b32 v75, 0 :: v_dual_mov_b32 v76, 0
	v_dual_mov_b32 v77, 0 :: v_dual_mov_b32 v78, 0
	v_dual_mov_b32 v79, 0 :: v_dual_mov_b32 v80, 0
	v_dual_mov_b32 v81, 0 :: v_dual_mov_b32 v82, 0
	v_dual_mov_b32 v83, 0 :: v_dual_mov_b32 v84, 0
	v_dual_mov_b32 v85, 0 :: v_dual_mov_b32 v86, 0
	v_dual_mov_b32 v87, 0 :: v_dual_mov_b32 v88, 0
	v_dual_mov_b32 v89, 0 :: v_dual_mov_b32 v90, 0
	v_dual_mov_b32 v91, 0 :: v_dual_mov_b32 v92, 0
	v_dual_mov_b32 v93, 0 :: v_dual_mov_b32 v94, 0
	v_dual_mov_b32 v95, 0 :: v_dual_mov_b32 v96, 0
	v_dual_mov_b32 v97, 0 :: v_dual_mov_b32 v98, 0
	v_dual_mov_b32 v99, 0 :: v_dual_mov_b32 v100, 0
	v_dual_mov_b32 v101, 0 :: v_dual_mov_b32 v102, 0
	v_dual_mov_b32 v103, 0 :: v_dual_mov_b32 v104, 0
	v_dual_mov_b32 v105, 0 :: v_dual_mov_b32 v106, 0
	v_dual_mov_b32 v107, 0 :: v_dual_mov_b32 v108, 0
	v_dual_mov_b32 v109, 0 :: v_dual_mov_b32 v110, 0
	v_dual_mov_b32 v111, 0 :: v_dual_mov_b32 v112, 0
	v_dual_mov_b32 v113, 0 :: v_dual_mov_b32 v114, 0
	v_dual_mov_b32 v115, 0 :: v_dual_mov_b32 v116, 0
	v_dual_mov_b32 v117, 0 :: v_dual_mov_b32 v118, 0
	v_dual_mov_b32 v119, 0 :: v_dual_mov_b32 v120, 0
	v_dual_mov_b32 v121, 0 :: v_dual_mov_b32 v122, 0
	v_dual_mov_b32 v123, 0 :: v_dual_mov_b32 v124, 0
	v_dual_mov_b32 v125, 0 :: v_dual_mov_b32 v126, 0
	v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
	v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0xf149f2ca
	s_waitcnt vmcnt(2)
	ds_store_b128 v156, v[163:166]
	ds_store_b128 v156, v[167:170] offset:272
	s_waitcnt vmcnt(0)
	v_perm_b32 v130, v175, v171, s24
	v_perm_b32 v131, v175, v171, s25
	v_perm_b32 v132, v176, v172, s24
	v_perm_b32 v133, v176, v172, s25
	v_perm_b32 v134, v177, v173, s24
	v_perm_b32 v135, v177, v173, s25
	v_perm_b32 v136, v178, v174, s24
	v_perm_b32 v137, v178, v174, s25
	ds_store_2addr_b32 v162, v130, v131 offset0:0 offset1:8
	ds_store_2addr_b32 v162, v132, v133 offset0:16 offset1:24
	ds_store_2addr_b32 v162, v134, v135 offset0:32 offset1:40
	ds_store_2addr_b32 v162, v136, v137 offset0:48 offset1:56
	s_waitcnt lgkmcnt(0)
	s_barrier
.LBB0_6:
	s_cmp_lt_u32 s27, s4
	s_cbranch_scc0 .LBB0_8
	s_clause 0x1
	global_load_b128 v[163:166], v155, s[16:17]
	global_load_b128 v[167:170], v155, s[18:19]
	s_clause 0x1
	global_load_b128 v[171:174], v159, s[20:21]
	global_load_b128 v[175:178], v159, s[22:23]
.LBB0_8:
	ds_load_b128 v[138:141], v154
	ds_load_b128 v[142:145], v154 offset:16
	ds_load_b128 v[179:182], v154 offset:32
	ds_load_b128 v[183:186], v154 offset:48
	v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0
	v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
	v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0
	v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v137, 0
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[130:137], v[138:145], v[1:8], v[130:137]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[130:137], v[179:186], v[9:16], v[130:137]
	ds_load_b128 v[138:141], v154 offset:64
	ds_load_b128 v[142:145], v154 offset:80
	ds_load_b128 v[179:182], v154 offset:96
	ds_load_b128 v[183:186], v154 offset:112
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[130:137], v[138:145], v[17:24], v[130:137]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[130:137], v[179:186], v[25:32], v[130:137]
	ds_load_b128 v[138:141], v154 offset:128
	ds_load_b128 v[142:145], v154 offset:144
	ds_load_b128 v[179:182], v154 offset:160
	ds_load_b128 v[183:186], v154 offset:176
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[130:137], v[138:145], v[33:40], v[130:137]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[130:137], v[179:186], v[41:48], v[130:137]
	ds_load_b128 v[138:141], v154 offset:192
	ds_load_b128 v[142:145], v154 offset:208
	ds_load_b128 v[179:182], v154 offset:224
	ds_load_b128 v[183:186], v154 offset:240
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[130:137], v[138:145], v[49:56], v[130:137]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[130:137], v[179:186], v[57:64], v[130:137]
	s_cmp_lt_u32 s27, s4
	s_cbranch_scc1 .LBB0_10
	v_cndmask_b32_e64 v130, v130, 0xf149f2ca, s8
	v_cndmask_b32_e64 v131, 0xf149f2ca, v131, s9
	v_cndmask_b32_e64 v132, v132, 0xf149f2ca, s10
	v_cndmask_b32_e64 v133, v133, 0xf149f2ca, s11
	v_cndmask_b32_e64 v134, v134, 0xf149f2ca, s12
	v_cndmask_b32_e64 v135, v135, 0xf149f2ca, s13
	v_cndmask_b32_e64 v136, v136, 0xf149f2ca, s14
	v_cndmask_b32_e64 v137, v137, 0xf149f2ca, s15
.LBB0_10:
	v_max3_f32 v138, v158, v130, v131
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_max3_f32 v138, v138, v132, v133
	v_max3_f32 v138, v138, v134, v135
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_max3_f32 v138, v138, v136, v137
	v_permlanex16_b32 v139, v138, s26, 0xfedcba98
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_max_f32_e32 v138, v138, v139
	v_sub_f32_e32 v139, v158, v138
	v_mov_b32_e32 v158, v138
	s_delay_alu instid0(VALU_DEP_2)
	v_exp_f32_e32 v139, v139
	v_sub_f32_e32 v130, v130, v138
	v_sub_f32_e32 v131, v131, v138
	v_sub_f32_e32 v132, v132, v138
	v_sub_f32_e32 v133, v133, v138
	v_sub_f32_e32 v134, v134, v138
	v_sub_f32_e32 v135, v135, v138
	v_sub_f32_e32 v136, v136, v138
	v_sub_f32_e32 v137, v137, v138
	v_mov_b32_e32 v138, v139
	v_exp_f32_e32 v130, v130
	v_dual_mul_f32 v65, v139, v65 :: v_dual_mul_f32 v66, v138, v66
	v_dual_mul_f32 v67, v139, v67 :: v_dual_mul_f32 v68, v138, v68
	v_dual_mul_f32 v69, v139, v69 :: v_dual_mul_f32 v70, v138, v70
	v_dual_mul_f32 v71, v139, v71 :: v_dual_mul_f32 v72, v138, v72
	v_exp_f32_e32 v131, v131
	v_dual_mul_f32 v73, v139, v73 :: v_dual_mul_f32 v74, v138, v74
	v_dual_mul_f32 v75, v139, v75 :: v_dual_mul_f32 v76, v138, v76
	v_dual_mul_f32 v77, v139, v77 :: v_dual_mul_f32 v78, v138, v78
	v_dual_mul_f32 v79, v139, v79 :: v_dual_mul_f32 v80, v138, v80
	v_exp_f32_e32 v132, v132
	v_dual_mul_f32 v81, v139, v81 :: v_dual_mul_f32 v82, v138, v82
	v_dual_mul_f32 v83, v139, v83 :: v_dual_mul_f32 v84, v138, v84
	v_dual_mul_f32 v85, v139, v85 :: v_dual_mul_f32 v86, v138, v86
	v_dual_mul_f32 v87, v139, v87 :: v_dual_mul_f32 v88, v138, v88
	v_exp_f32_e32 v133, v133
	v_dual_mul_f32 v89, v139, v89 :: v_dual_mul_f32 v90, v138, v90
	v_dual_mul_f32 v91, v139, v91 :: v_dual_mul_f32 v92, v138, v92
	v_dual_mul_f32 v93, v139, v93 :: v_dual_mul_f32 v94, v138, v94
	v_dual_mul_f32 v95, v139, v95 :: v_dual_mul_f32 v96, v138, v96
	v_exp_f32_e32 v134, v134
	v_dual_mul_f32 v97, v139, v97 :: v_dual_mul_f32 v98, v138, v98
	v_dual_mul_f32 v99, v139, v99 :: v_dual_mul_f32 v100, v138, v100
	v_dual_mul_f32 v101, v139, v101 :: v_dual_mul_f32 v102, v138, v102
	v_dual_mul_f32 v103, v139, v103 :: v_dual_mul_f32 v104, v138, v104
	v_exp_f32_e32 v135, v135
	v_dual_mul_f32 v105, v139, v105 :: v_dual_mul_f32 v106, v138, v106
	v_dual_mul_f32 v107, v139, v107 :: v_dual_mul_f32 v108, v138, v108
	v_dual_mul_f32 v109, v139, v109 :: v_dual_mul_f32 v110, v138, v110
	v_dual_mul_f32 v111, v139, v111 :: v_dual_mul_f32 v112, v138, v112
	v_exp_f32_e32 v136, v136
	v_dual_mul_f32 v113, v139, v113 :: v_dual_mul_f32 v114, v138, v114
	v_dual_mul_f32 v115, v139, v115 :: v_dual_mul_f32 v116, v138, v116
	v_dual_mul_f32 v117, v139, v117 :: v_dual_mul_f32 v118, v138, v118
	v_dual_mul_f32 v119, v139, v119 :: v_dual_mul_f32 v120, v138, v120
	v_exp_f32_e32 v137, v137
	v_dual_mul_f32 v121, v139, v121 :: v_dual_mul_f32 v122, v138, v122
	v_dual_mul_f32 v123, v139, v123 :: v_dual_mul_f32 v124, v138, v124
	v_dual_mul_f32 v125, v139, v125 :: v_dual_mul_f32 v126, v138, v126
	v_dual_mul_f32 v127, v139, v127 :: v_dual_mul_f32 v128, v138, v128
	v_dual_add_f32 v140, v130, v131 :: v_dual_add_f32 v141, v132, v133
	v_dual_add_f32 v142, v134, v135 :: v_dual_add_f32 v143, v136, v137
	v_cvt_pk_rtz_f16_f32_e32 v144, v130, v131
	v_cvt_pk_rtz_f16_f32_e32 v145, v132, v133
	v_cvt_pk_rtz_f16_f32_e32 v146, v134, v135
	v_cvt_pk_rtz_f16_f32_e32 v147, v136, v137
	v_add_f32_e32 v140, v140, v141
	v_add_f32_e32 v142, v142, v143
	v_permlanex16_b32 v148, v144, s26, 0xfedcba98
	v_permlanex16_b32 v149, v145, s26, 0xfedcba98
	v_permlanex16_b32 v150, v146, s26, 0xfedcba98
	v_permlanex16_b32 v151, v147, s26, 0xfedcba98
	v_add_f32_e32 v140, v140, v142
	v_cndmask_b32_e64 v130, v148, v144, s7
	v_cndmask_b32_e64 v131, v149, v145, s7
	v_cndmask_b32_e64 v132, v150, v146, s7
	v_cndmask_b32_e64 v133, v151, v147, s7
	v_permlanex16_b32 v141, v140, s26, 0xfedcba98
	v_cndmask_b32_e64 v134, v144, v148, s7
	v_cndmask_b32_e64 v135, v145, v149, s7
	v_cndmask_b32_e64 v136, v146, v150, s7
	v_cndmask_b32_e64 v137, v147, v151, s7
	v_add_f32_e32 v140, v140, v141
	s_delay_alu instid0(VALU_DEP_1)
	v_fma_f32 v157, v157, v139, v140
	ds_load_b128 v[138:141], v160 offset:4352
	ds_load_b128 v[142:145], v161 offset:4352
	ds_load_b128 v[179:182], v160 offset:4864
	ds_load_b128 v[183:186], v161 offset:4864
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[65:72], v[138:145], v[130:137], v[65:72]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[73:80], v[179:186], v[130:137], v[73:80]
	ds_load_b128 v[138:141], v160 offset:5376
	ds_load_b128 v[142:145], v161 offset:5376
	ds_load_b128 v[179:182], v160 offset:5888
	ds_load_b128 v[183:186], v161 offset:5888
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[81:88], v[138:145], v[130:137], v[81:88]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[89:96], v[179:186], v[130:137], v[89:96]
	ds_load_b128 v[138:141], v160 offset:6400
	ds_load_b128 v[142:145], v161 offset:6400
	ds_load_b128 v[179:182], v160 offset:6912
	ds_load_b128 v[183:186], v161 offset:6912
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[97:104], v[138:145], v[130:137], v[97:104]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[105:112], v[179:186], v[130:137], v[105:112]
	ds_load_b128 v[138:141], v160 offset:7424
	ds_load_b128 v[142:145], v161 offset:7424
	ds_load_b128 v[179:182], v160 offset:7936
	ds_load_b128 v[183:186], v161 offset:7936
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[113:120], v[138:145], v[130:137], v[113:120]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[121:128], v[179:186], v[130:137], v[121:128]
	s_cmp_lt_u32 s27, s4
	s_cbranch_scc0 .LBB0_12
	s_add_u32 s16, s16, 0x30000
	s_addc_u32 s17, s17, 0
	s_add_u32 s18, s18, 0x30000
	s_addc_u32 s19, s19, 0
	s_add_u32 s20, s20, 0x30000
	s_addc_u32 s21, s21, 0
	s_add_u32 s22, s22, 0x30000
	s_addc_u32 s23, s23, 0
	s_waitcnt vmcnt(0)
	v_perm_b32 v130, v175, v171, s24
	v_perm_b32 v131, v175, v171, s25
	v_perm_b32 v132, v176, v172, s24
	v_perm_b32 v133, v176, v172, s25
	v_perm_b32 v134, v177, v173, s24
	v_perm_b32 v135, v177, v173, s25
	v_perm_b32 v136, v178, v174, s24
	v_perm_b32 v137, v178, v174, s25
	s_barrier
	ds_store_b128 v156, v[163:166]
	ds_store_b128 v156, v[167:170] offset:272
	ds_store_2addr_b32 v162, v130, v131 offset0:0 offset1:8
	ds_store_2addr_b32 v162, v132, v133 offset0:16 offset1:24
	ds_store_2addr_b32 v162, v134, v135 offset0:32 offset1:40
	ds_store_2addr_b32 v162, v136, v137 offset0:48 offset1:56
	s_add_i32 s27, s27, 1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_branch .LBB0_6
.LBB0_12:
	v_rcp_f32_e32 v32, v157
	v_lshlrev_b32_e32 v33, 4, v0
	s_lshl_b32 s0, s4, 17
	s_lshl_b32 s1, s5, 10
	s_lshl_b32 s6, s6, 8
	s_add_u32 s0, s0, s1
	s_add_u32 s0, s0, s6
	s_add_u32 s2, s2, s0
	s_addc_u32 s3, s3, 0
	v_lshl_or_b32 v33, v153, 13, v33
	s_delay_alu instid0(TRANS32_DEP_1)
	v_fma_mixlo_f16 v0, v32, v65, 0
	v_fma_mixlo_f16 v1, v32, v67, 0
	v_fma_mixlo_f16 v2, v32, v69, 0
	v_fma_mixlo_f16 v3, v32, v71, 0
	v_fma_mixhi_f16 v0, v32, v66, 0
	v_fma_mixhi_f16 v1, v32, v68, 0
	v_fma_mixhi_f16 v2, v32, v70, 0
	v_fma_mixhi_f16 v3, v32, v72, 0
	v_fma_mixlo_f16 v4, v32, v73, 0
	v_fma_mixlo_f16 v5, v32, v75, 0
	v_fma_mixlo_f16 v6, v32, v77, 0
	v_fma_mixlo_f16 v7, v32, v79, 0
	v_fma_mixhi_f16 v4, v32, v74, 0
	v_fma_mixhi_f16 v5, v32, v76, 0
	v_fma_mixhi_f16 v6, v32, v78, 0
	v_fma_mixhi_f16 v7, v32, v80, 0
	v_fma_mixlo_f16 v8, v32, v81, 0
	v_fma_mixlo_f16 v9, v32, v83, 0
	v_fma_mixlo_f16 v10, v32, v85, 0
	v_fma_mixlo_f16 v11, v32, v87, 0
	v_fma_mixhi_f16 v8, v32, v82, 0
	v_fma_mixhi_f16 v9, v32, v84, 0
	v_fma_mixhi_f16 v10, v32, v86, 0
	v_fma_mixhi_f16 v11, v32, v88, 0
	v_fma_mixlo_f16 v12, v32, v89, 0
	v_fma_mixlo_f16 v13, v32, v91, 0
	v_fma_mixlo_f16 v14, v32, v93, 0
	v_fma_mixlo_f16 v15, v32, v95, 0
	v_fma_mixhi_f16 v12, v32, v90, 0
	v_fma_mixhi_f16 v13, v32, v92, 0
	v_fma_mixhi_f16 v14, v32, v94, 0
	v_fma_mixhi_f16 v15, v32, v96, 0
	v_fma_mixlo_f16 v16, v32, v97, 0
	v_fma_mixlo_f16 v17, v32, v99, 0
	v_fma_mixlo_f16 v18, v32, v101, 0
	v_fma_mixlo_f16 v19, v32, v103, 0
	v_fma_mixhi_f16 v16, v32, v98, 0
	v_fma_mixhi_f16 v17, v32, v100, 0
	v_fma_mixhi_f16 v18, v32, v102, 0
	v_fma_mixhi_f16 v19, v32, v104, 0
	v_fma_mixlo_f16 v20, v32, v105, 0
	v_fma_mixlo_f16 v21, v32, v107, 0
	v_fma_mixlo_f16 v22, v32, v109, 0
	v_fma_mixlo_f16 v23, v32, v111, 0
	v_fma_mixhi_f16 v20, v32, v106, 0
	v_fma_mixhi_f16 v21, v32, v108, 0
	v_fma_mixhi_f16 v22, v32, v110, 0
	v_fma_mixhi_f16 v23, v32, v112, 0
	v_fma_mixlo_f16 v24, v32, v113, 0
	v_fma_mixlo_f16 v25, v32, v115, 0
	v_fma_mixlo_f16 v26, v32, v117, 0
	v_fma_mixlo_f16 v27, v32, v119, 0
	v_fma_mixhi_f16 v24, v32, v114, 0
	v_fma_mixhi_f16 v25, v32, v116, 0
	v_fma_mixhi_f16 v26, v32, v118, 0
	v_fma_mixhi_f16 v27, v32, v120, 0
	v_fma_mixlo_f16 v28, v32, v121, 0
	v_fma_mixlo_f16 v29, v32, v123, 0
	v_fma_mixlo_f16 v30, v32, v125, 0
	v_fma_mixlo_f16 v31, v32, v127, 0
	v_fma_mixhi_f16 v28, v32, v122, 0
	v_fma_mixhi_f16 v29, v32, v124, 0
	v_fma_mixhi_f16 v30, v32, v126, 0
	v_fma_mixhi_f16 v31, v32, v128, 0
	s_clause 0x7
	global_store_b128 v33, v[0:3], s[2:3]
	global_store_b128 v33, v[4:7], s[2:3] offset:32
	global_store_b128 v33, v[8:11], s[2:3] offset:64
	global_store_b128 v33, v[12:15], s[2:3] offset:96
	global_store_b128 v33, v[16:19], s[2:3] offset:128
	global_store_b128 v33, v[20:23], s[2:3] offset:160
	global_store_b128 v33, v[24:27], s[2:3] offset:192
	global_store_b128 v33, v[28:31], s[2:3] offset:224
	s_nop 0
	s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
	s_endpgm
	.p2alignl 7, 0xbf9f0000
	.fill 96, 4, 0xbf9f0000