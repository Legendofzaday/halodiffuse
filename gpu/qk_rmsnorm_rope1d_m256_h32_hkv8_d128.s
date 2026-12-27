.text
.globl qk_rmsnorm_rope1d_m256_h32_hkv8_d128
.p2align 8
qk_rmsnorm_rope1d_m256_h32_hkv8_d128:
	s_cvt_f32_u32 s8, s7
	s_mulk_i32 s7, 0x3000
	s_lshl_b32 s9, s6, 11
	s_add_u32 s7, s7, s9
	s_add_u32 s0, s0, s7
	s_addc_u32 s1, s1, 0
	s_cmp_ge_u32 s6, 4
	s_cselect_b64 s[2:3], s[4:5], s[2:3]
	v_dual_mov_b32 v11, 0 :: v_dual_and_b32 v14, 15, v0
	v_dual_mov_b32 v10, 0 :: v_dual_lshlrev_b32 v9, 4, v0
	v_lshlrev_b32_e32 v6, 3, v14
	v_cvt_f32_ubyte0_e32 v14, v14
	v_and_or_b32 v9, 0x700, v9, v6
	s_clause 0x1
	global_load_b64 v[0:1], v9, s[0:1]
	global_load_b64 v[2:3], v9, s[0:1] offset:128
	s_clause 0x1
	global_load_b64 v[4:5], v6, s[2:3]
	global_load_b64 v[6:7], v6, s[2:3] offset:128
	s_mul_f32 s8, s8, 0x3e22f983
	s_brev_b32 s9, 60
	v_mul_f32_e32 v14, 0xbf9f73da, v14
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)
	v_exp_f32_e32 v14, v14
	v_mul_f32_e32 v14, s8, v14
	s_delay_alu instid0(VALU_DEP_1)
	v_mul_f32_e32 v17, 0x3f4e4bac, v14
	v_mul_f32_e32 v19, 0x3f263ddf, v14
	v_mul_f32_e32 v21, 0x3f05f6ed, v14
	v_cos_f32_e32 v15, v14
	v_sin_f32_e32 v14, v14
	v_cos_f32_e32 v16, v17
	v_sin_f32_e32 v17, v17
	v_cos_f32_e32 v18, v19
	v_sin_f32_e32 v19, v19
	v_cos_f32_e32 v20, v21
	v_sin_f32_e32 v21, v21
	s_waitcnt vmcnt(3)
	v_dot2acc_f32_f16 v10, v0, v0
	v_dot2acc_f32_f16 v11, v1, v1
	s_waitcnt vmcnt(2)
	v_dot2acc_f32_f16 v10, v2, v2
	v_dot2acc_f32_f16 v11, v3, v3
	v_add_f32_e32 v10, v10, v11
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_add_f32_dpp v10, v10, v10 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_add_f32_dpp v10, v10, v10 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)
	v_fmaak_f32 v10, s9, v10, 0x358637bd
	v_rsq_f32_e32 v10, v10
	s_waitcnt vmcnt(1)
	v_fma_mix_f32 v8, v0, v4, neg(0) op_sel_hi:[1,1,0]
	v_fma_mix_f32 v11, v0, v4, neg(0) op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v4, v1, v5, neg(0) op_sel_hi:[1,1,0]
	v_fma_mix_f32 v1, v1, v5, neg(0) op_sel:[1,1,0] op_sel_hi:[1,1,0]
	s_waitcnt vmcnt(0)
	v_fma_mix_f32 v12, v2, v6, neg(0) op_sel_hi:[1,1,0]
	v_fma_mix_f32 v5, v2, v6, neg(0) op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v0, v3, v7, neg(0) op_sel_hi:[1,1,0]
	v_fma_mix_f32 v3, v3, v7, neg(0) op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_dual_mul_f32 v8, v10, v8 :: v_dual_mul_f32 v11, v11, v10
	v_dual_mul_f32 v4, v10, v4 :: v_dual_mul_f32 v1, v1, v10
	v_dual_mul_f32 v12, v10, v12 :: v_dual_mul_f32 v5, v5, v10
	v_dual_mul_f32 v0, v10, v0 :: v_dual_mul_f32 v3, v3, v10
	v_dual_mul_f32 v2, v14, v12 :: v_dual_mul_f32 v7, v8, v14
	v_dual_mul_f32 v6, v17, v5 :: v_dual_mul_f32 v13, v4, v19
	v_dual_mul_f32 v10, v1, v21 :: v_dual_mul_f32 v19, v0, v19
	v_dual_mul_f32 v14, v11, v17 :: v_dual_mul_f32 v21, v21, v3
	v_fma_mixhi_f16 v3, v3, v20, v10
	v_fma_mixhi_f16 v1, v1, v20, -v21
	v_fma_mixlo_f16 v3, v0, v18, v13
	v_fma_mixlo_f16 v0, v8, v15, -v2
	v_fma_mixlo_f16 v2, v12, v15, v7
	v_fma_mixlo_f16 v1, v4, v18, -v19
	v_fma_mixhi_f16 v0, v11, v16, -v6
	v_fma_mixhi_f16 v2, v5, v16, v14
	s_clause 0x1
	global_store_b64 v9, v[0:1], s[0:1]
	global_store_b64 v9, v[2:3], s[0:1] offset:128
	s_endpgm
	.p2alignl 7, 0xbf9f0000
	.fill 96, 4, 0xbf9f0000