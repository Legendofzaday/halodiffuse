.text
.globl rmsnorm_m256_d2560
.p2align 8
rmsnorm_m256_d2560:
	v_readfirstlane_b32 s7, v0
	v_dual_mov_b32 v41, 0 :: v_dual_and_b32 v40, 31, v0
	s_lshr_b32 s7, s7, 5
	s_mulk_i32 s6, 0x2800
	v_dual_mov_b32 v43, 0 :: v_dual_lshlrev_b32 v40, 4, v40
	s_mul_i32 s8, s7, 0xa00
	v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
	s_add_u32 s8, s6, s8
	s_add_u32 s0, s0, s8
	s_addc_u32 s1, s1, 0
	s_clause 0x4
	global_load_b128 v[0:3], v40, s[0:1]
	global_load_b128 v[4:7], v40, s[0:1] offset:512
	global_load_b128 v[8:11], v40, s[0:1] offset:1024
	global_load_b128 v[12:15], v40, s[0:1] offset:1536
	global_load_b128 v[16:19], v40, s[0:1] offset:2048
	s_and_b32 s9, s7, 1
	s_mulk_i32 s9, 0xa00
	s_add_u32 s2, s2, s9
	s_addc_u32 s3, s3, 0
	s_clause 0x4
	global_load_b128 v[20:23], v40, s[2:3]
	global_load_b128 v[24:27], v40, s[2:3] offset:512
	global_load_b128 v[28:31], v40, s[2:3] offset:1024
	global_load_b128 v[32:35], v40, s[2:3] offset:1536
	global_load_b128 v[36:39], v40, s[2:3] offset:2048
	s_waitcnt vmcnt(9)
	v_dot2acc_f32_f16 v41, v0, v0
	v_dot2acc_f32_f16 v43, v1, v1
	v_dot2acc_f32_f16 v44, v2, v2
	v_dot2acc_f32_f16 v45, v3, v3
	s_waitcnt vmcnt(8)
	v_dot2acc_f32_f16 v41, v4, v4
	v_dot2acc_f32_f16 v43, v5, v5
	v_dot2acc_f32_f16 v44, v6, v6
	v_dot2acc_f32_f16 v45, v7, v7
	s_waitcnt vmcnt(7)
	v_dot2acc_f32_f16 v41, v8, v8
	v_dot2acc_f32_f16 v43, v9, v9
	v_dot2acc_f32_f16 v44, v10, v10
	v_dot2acc_f32_f16 v45, v11, v11
	s_waitcnt vmcnt(6)
	v_dot2acc_f32_f16 v41, v12, v12
	v_dot2acc_f32_f16 v43, v13, v13
	v_dot2acc_f32_f16 v44, v14, v14
	v_dot2acc_f32_f16 v45, v15, v15
	s_waitcnt vmcnt(5)
	v_dot2acc_f32_f16 v41, v16, v16
	v_dot2acc_f32_f16 v43, v17, v17
	v_dot2acc_f32_f16 v44, v18, v18
	v_dot2acc_f32_f16 v45, v19, v19
	s_add_u32 s4, s4, s8
	s_addc_u32 s5, s5, 0
	s_lshl_b32 s6, s7, 2
	v_dual_add_f32 v41, v41, v43 :: v_dual_add_f32 v44, v44, v45
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_f32_e32 v41, v41, v44
	v_add_f32_dpp v41, v41, v41 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_f32_dpp v41, v41, v41 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp v41, v41, v41 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_f32_dpp v41, v41, v41 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_readlane_b32 s9, v41, 16
	s_mov_b32 exec_lo, 1
	v_dual_add_f32 v41, s9, v41 :: v_dual_mov_b32 v42, s6
	ds_store_b32 v42, v41
	s_mov_b32 exec_lo, -1
	s_and_b32 s7, s7, 2
	s_lshl_b32 s7, s7, 2
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v41, s7
	v_mov_b32_e32 v43, 0x358637bd
	s_barrier
	ds_load_b64 v[41:42], v41
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v41, v41, v42
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_fmac_f32_e32 v43, 0x39cccccd, v41
	v_rsq_f32_e32 v41, v43
	s_delay_alu instid0(TRANS32_DEP_1)
	v_readfirstlane_b32 s7, v41
	v_fma_mix_f32 v41, v0, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v42, v1, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v43, v2, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v44, v3, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v0, v0, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v1, v1, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v2, v2, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v3, v3, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(4)
	v_fma_mixhi_f16 v0, v0, v20, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v1, v1, v21, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v2, v2, v22, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v3, v3, v23, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v0, v41, v20, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v1, v42, v21, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v2, v43, v22, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v3, v44, v23, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v4, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v42, v5, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v43, v6, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v44, v7, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v4, v4, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v5, v5, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v6, v6, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v7, v7, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(3)
	v_fma_mixhi_f16 v4, v4, v24, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v5, v5, v25, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v6, v6, v26, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v7, v7, v27, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v4, v41, v24, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v5, v42, v25, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v6, v43, v26, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v7, v44, v27, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v8, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v42, v9, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v43, v10, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v44, v11, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v8, v8, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v9, v9, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v10, v10, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v11, v11, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(2)
	v_fma_mixhi_f16 v8, v8, v28, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v9, v9, v29, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v10, v10, v30, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v11, v11, v31, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v8, v41, v28, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v9, v42, v29, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v10, v43, v30, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v11, v44, v31, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v12, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v42, v13, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v43, v14, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v44, v15, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v12, v12, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v13, v13, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v14, v14, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v15, v15, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(1)
	v_fma_mixhi_f16 v12, v12, v32, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v13, v13, v33, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v14, v14, v34, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v15, v15, v35, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v12, v41, v32, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v13, v42, v33, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v14, v43, v34, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v15, v44, v35, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v16, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v42, v17, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v43, v18, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v44, v19, s7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v16, v16, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v17, v17, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v18, v18, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v19, v19, s7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(0)
	v_fma_mixhi_f16 v16, v16, v36, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v17, v17, v37, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v18, v18, v38, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixhi_f16 v19, v19, v39, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v16, v41, v36, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v17, v42, v37, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v18, v43, v38, 0 op_sel_hi:[0,1,0]
	v_fma_mixlo_f16 v19, v44, v39, 0 op_sel_hi:[0,1,0]
	s_clause 0x4
	global_store_b128 v40, v[0:3], s[4:5]
	global_store_b128 v40, v[4:7], s[4:5] offset:512
	global_store_b128 v40, v[8:11], s[4:5] offset:1024
	global_store_b128 v40, v[12:15], s[4:5] offset:1536
	global_store_b128 v40, v[16:19], s[4:5] offset:2048
	s_endpgm
	.p2alignl 7, 0xbf9f0000
	.fill 96, 4, 0xbf9f0000