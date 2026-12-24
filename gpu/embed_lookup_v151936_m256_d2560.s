.text
.globl embed_lookup_v151936_m256_d2560
.p2align 8
embed_lookup_v151936_m256_d2560:
	s_lshl_b32 s8, s6, 2
	s_load_b32 s7, s[0:1], s8
	v_readfirstlane_b32 s9, v0
	v_lshlrev_b32_e32 v20, 4, v0
	s_lshl_b32 s9, s9, 6
	s_add_u32 s2, s2, s9
	s_addc_u32 s3, s3, 0
	s_waitcnt lgkmcnt(0)
	s_min_u32 s7, s7, 0x2517f
	s_mulk_i32 s7, 0x1400
	s_add_u32 s2, s2, s7
	s_addc_u32 s3, s3, 0
	s_clause 0x4
	global_load_b128 v[0:3], v20, s[2:3] slc
	global_load_b128 v[4:7], v20, s[2:3] offset:512 slc
	global_load_b128 v[8:11], v20, s[2:3] offset:1024 slc
	global_load_b128 v[12:15], v20, s[2:3] offset:1536 slc
	global_load_b128 v[16:19], v20, s[2:3] offset:2048 slc
	s_mulk_i32 s6, 0x1400
	s_add_u32 s6, s6, s9
	s_add_u32 s4, s4, s6
	s_addc_u32 s5, s5, 0
	s_waitcnt vmcnt(4)
	global_store_b128 v20, v[0:3], s[4:5]
	s_waitcnt vmcnt(3)
	global_store_b128 v20, v[4:7], s[4:5] offset:512
	s_waitcnt vmcnt(2)
	global_store_b128 v20, v[8:11], s[4:5] offset:1024
	s_waitcnt vmcnt(1)
	global_store_b128 v20, v[12:15], s[4:5] offset:1536
	s_waitcnt vmcnt(0)
	global_store_b128 v20, v[16:19], s[4:5] offset:2048
	s_endpgm
	.p2alignl 7, 0xbf9f0000
	.fill 96, 4, 0xbf9f0000