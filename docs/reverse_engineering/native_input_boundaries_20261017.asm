; 本地 1.10a 只读逆向证据，未运行游戏或进行实机验收。
; SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e

; 角色更新先于输入
0046DF77  call      eax
0046DF79  add       edi, 1

; 输入分发调用
0046DFAE  call      0x463ce0

; 原生帧推进
00438C60  mov       eax, 1
00438C65  push      esi
00438C66  mov       esi, ecx
00438C68  add       dword ptr [esi + 0x144], eax
00438C6E  add       word ptr [esi + 0x142], ax
00438C75  movzx     eax, word ptr [esi + 0x142]
00438C7C  cmp       ax, word ptr [esi + 0x14c]
00438C83  jl        0x438c9a
00438C85  mov       eax, dword ptr [esi]
00438C87  mov       edx, dword ptr [eax + 0x20]
00438C8A  call      edx
00438C8C  test      al, al
00438C8E  je        0x438c9a
00438C90  mov       eax, dword ptr [esi]
00438C92  mov       edx, dword ptr [eax + 0x14]
00438C95  mov       ecx, esi
00438C97  pop       esi
00438C98  jmp       edx
00438C9A  xor       al, al
00438C9C  pop       esi
00438C9D  ret       
00438C9E  int3      
00438C9F  int3      
00438CA0  mov       ax, word ptr [esp + 4]
00438CA5  mov       edx, dword ptr [ecx]
00438CA7  mov       word ptr [ecx + 0x13c], ax
00438CAE  mov       eax, dword ptr [edx + 0x10]
00438CB1  call      eax
00438CB3  ret       4
00438CB6  int3      
00438CB7  int3      
00438CB8  int3      
00438CB9  int3      

; 灵梦输入分支与锁标志
004AE670  sub       esp, 8
004AE673  push      ebx
004AE674  push      esi
004AE675  mov       esi, ecx
004AE677  mov       eax, dword ptr [esi + 0x15c]
004AE67D  movzx     ecx, word ptr [eax + 0x12]
004AE681  mov       edx, dword ptr [esi + 0x158]
004AE687  mov       eax, dword ptr [edx + 0x4c]
004AE68A  mov       ebx, eax
004AE68C  mov       dword ptr [esp + 8], ecx
004AE690  and       eax, 0x200000
004AE695  push      edi
004AE696  and       ebx, 0x20
004AE699  mov       ecx, esi
004AE69B  mov       dword ptr [esp + 0x10], ebx
004AE69F  mov       edi, eax
004AE6A1  call      0x487890
004AE6A6  test      al, al
004AE6A8  jne       0x4ae8fa
004AE6AE  test      ebx, ebx
004AE6B0  push      ebp
004AE6B1  jne       0x4ae6bb
004AE6B3  test      edi, edi
004AE6B5  je        0x4ae7c5
004AE6BB  mov       eax, dword ptr [esi + 0x7c8]
004AE6C1  cmp       eax, 0x2bc
004AE6C6  jb        0x4ae6ee
004AE6C8  cmp       eax, 0x320
004AE6CD  jae       0x4ae6ee
004AE6CF  movzx     ecx, word ptr [esi + 0x7c8]
004AE6D6  mov       eax, dword ptr [esi]
004AE6D8  mov       edx, dword ptr [eax + 8]
004AE6DB  push      ecx
004AE6DC  mov       ecx, esi
004AE6DE  call      edx
004AE6E0  pop       ebp
004AE6E1  pop       edi
004AE6E2  mov       ecx, esi
004AE6E4  pop       esi
004AE6E5  pop       ebx
004AE6E6  add       esp, 8
004AE6E9  jmp       0x46d950
004AE6EE  test      ebx, ebx
004AE6F0  jne       0x4ae6fa
004AE6F2  test      edi, edi
004AE6F4  je        0x4ae7c5
004AE6FA  mov       ecx, esi
004AE6FC  call      0x439850
004AE701  cmp       byte ptr [esi + 0x4c4], 0
004AE708  sete      cl
004AE70B  test      cl, al
004AE70D  je        0x4ae762
004AE70F  test      edi, edi
004AE711  je        0x4ae72a
004AE713  cmp       word ptr [esp + 0x10], 0xa
004AE719  jl        0x4ae72a
004AE71B  mov       ecx, esi
004AE71D  call      0x487900
004AE722  test      al, al
004AE724  jne       0x4ae8f9
004AE72A  mov       ecx, esi
004AE72C  call      0x487990
004AE731  test      al, al
004AE733  jne       0x4ae8f9
004AE739  movsx     ebp, word ptr [esp + 0x10]
004AE73E  push      edi
004AE73F  push      ebp
004AE740  mov       ecx, esi
004AE742  call      0x489e90
004AE747  test      al, al
004AE749  jne       0x4ae8f9
004AE74F  push      edi
004AE750  push      ebp
004AE751  mov       ecx, esi
004AE753  call      0x48a220
004AE758  test      al, al
004AE75A  jne       0x4ae8f9
004AE760  jmp       0x4ae7c5
004AE762  mov       ecx, esi
004AE764  call      0x487ab0
004AE769  test      al, al
004AE76B  jne       0x4ae8f9
004AE771  movsx     ebx, word ptr [esp + 0x10]
004AE776  xor       edx, edx
004AE778  cmp       dword ptr [esi + 0x52c], 0xa
004AE77F  push      2
004AE781  sete      dl
004AE784  mov       ecx, esi
004AE786  add       edx, 2
004AE789  mov       ebp, edx
004AE78B  push      ebp
004AE78C  push      edi
004AE78D  push      ebx
004AE78E  call      0x48a380
004AE793  test      al, al
004AE795  jne       0x4ae8f9
004AE79B  push      2
004AE79D  push      ebp
004AE79E  push      edi
004AE79F  push      ebx
004AE7A0  mov       ecx, esi
004AE7A2  call      0x48a470
004AE7A7  test      al, al
004AE7A9  jne       0x4ae8f9
004AE7AF  push      ebp
004AE7B0  push      edi
004AE7B1  push      ebx
004AE7B2  mov       ecx, esi
004AE7B4  call      0x48a560
004AE7B9  test      al, al

; 地面高跳不检查接触
00487900  push      esi
00487901  mov       esi, ecx
00487903  cmp       dword ptr [esi + 0x758], 0
0048790A  jge       0x487989
0048790C  movsx     eax, byte ptr [esi + 0x104]
00487913  mov       ecx, dword ptr [esi + 0x754]
00487919  imul      eax, ecx
0048791C  test      eax, eax
0048791E  jle       0x487941
00487920  fldz      
00487922  mov       ecx, esi
00487924  fstp      dword ptr [esi + 0x12c]
0048792A  call      0x46d950
0048792F  mov       eax, dword ptr [esi]
00487931  mov       edx, dword ptr [eax + 8]
00487934  push      0xd1
00487939  mov       ecx, esi
0048793B  call      edx
0048793D  mov       al, 1
0048793F  pop       esi
00487940  ret       
00487941  jge       0x487964
00487943  fldz      
00487945  mov       ecx, esi
00487947  fstp      dword ptr [esi + 0x12c]
0048794D  call      0x46d950
00487952  mov       eax, dword ptr [esi]
00487954  mov       edx, dword ptr [eax + 8]
00487957  push      0xd2
0048795C  mov       ecx, esi
0048795E  call      edx
00487960  mov       al, 1
00487962  pop       esi
00487963  ret       
00487964  test      ecx, ecx
00487966  jne       0x487989
00487968  fldz      
0048796A  mov       ecx, esi
0048796C  fstp      dword ptr [esi + 0x12c]
00487972  call      0x46d950
00487977  mov       eax, dword ptr [esi]
00487979  mov       edx, dword ptr [eax + 8]
0048797C  push      0xd0
00487981  mov       ecx, esi
00487983  call      edx
00487985  mov       al, 1
00487987  pop       esi
00487988  ret       
00487989  xor       al, al
0048798B  pop       esi
0048798C  ret       

; 空冲接触与资源分支
0048A380  push      esi
0048A381  mov       esi, ecx
0048A383  movsx     eax, byte ptr [esi + 0x49b]
0048A38A  cmp       eax, dword ptr [esp + 0x10]
0048A38E  jge       0x48a464
0048A394  cmp       word ptr [esi + 0x13c], 0xca
0048A39D  jne       0x48a3b0
0048A39F  movsx     ecx, word ptr [esi + 0x13e]
0048A3A6  cmp       ecx, dword ptr [esp + 0x14]
0048A3AA  jl        0x48a464
0048A3B0  mov       eax, dword ptr [esi + 0x7c4]
0048A3B6  test      al, 1
0048A3B8  je        0x48a3c3
0048A3BA  cmp       byte ptr [esi + 0x104], 1
0048A3C1  je        0x48a3d8
0048A3C3  test      al, 2
0048A3C5  je        0x48a464
0048A3CB  cmp       byte ptr [esi + 0x104], 0xff
0048A3D2  jne       0x48a464
0048A3D8  push      0xca
0048A3DD  mov       ecx, esi
0048A3DF  call      0x489610
0048A3E4  movsx     edx, ax
0048A3E7  cmp       dword ptr [esp + 8], edx
0048A3EB  jle       0x48a3f4
0048A3ED  cmp       dword ptr [esp + 0xc], 0
0048A3F2  je        0x48a464
0048A3F4  fldz      
0048A3F6  fcom      dword ptr [esi + 0xf8]
0048A3FC  fnstsw    ax
0048A3FE  test      ah, 1
0048A401  je        0x48a416
0048A403  fld       dword ptr [esi + 0xf0]
0048A409  fcomp     qword ptr [0x857b20]
0048A40F  fnstsw    ax
0048A411  test      ah, 0x41
0048A414  jne       0x48a462
0048A416  movzx     ecx, word ptr [esi + 0x13c]
0048A41D  cmp       cx, 0x12b
0048A422  jle       0x48a433
0048A424  mov       eax, dword ptr [esi + 0x190]
0048A42A  test      eax, eax
0048A42C  je        0x48a433
0048A42E  cmp       eax, 3
0048A431  jne       0x48a43a
0048A433  cmp       cx, 0x12c
0048A438  jge       0x48a462
0048A43A  mov       ecx, esi
0048A43C  fstp      dword ptr [esi + 0x12c]
0048A442  call      0x46d950
0048A447  mov       eax, dword ptr [esi]
0048A449  mov       edx, dword ptr [eax + 8]
0048A44C  add       byte ptr [esi + 0x49b], 1
0048A453  push      0xca
0048A458  mov       ecx, esi
0048A45A  call      edx
0048A45C  mov       al, 1
0048A45E  pop       esi
0048A45F  ret       0x10
0048A462  fstp      st(0)
0048A464  xor       al, al
0048A466  pop       esi
0048A467  ret       0x10
0048A46A  int3      
0048A46B  int3      
0048A46C  int3      
0048A46D  int3      

; 飞行接触与资源分支
0048A560  push      esi
0048A561  mov       esi, ecx
0048A563  movsx     eax, byte ptr [esi + 0x49b]
0048A56A  cmp       eax, dword ptr [esp + 0x10]
0048A56E  jge       0x48a6eb
0048A574  cmp       dword ptr [esi + 0x768], 1
0048A57B  jb        0x48a6eb
0048A581  cmp       dword ptr [esi + 0x754], 0
0048A588  jne       0x48a597
0048A58A  cmp       dword ptr [esi + 0x758], 0
0048A591  je        0x48a6eb
0048A597  fldz      
0048A599  fcomp     dword ptr [esi + 0xf8]
0048A59F  fnstsw    ax
0048A5A1  test      ah, 1
0048A5A4  je        0x48a5bd
0048A5A6  fld       dword ptr [esi + 0xf0]
0048A5AC  fcomp     qword ptr [0x857b20]
0048A5B2  fnstsw    ax
0048A5B4  test      ah, 0x41
0048A5B7  jne       0x48a6eb
0048A5BD  push      0xd6
0048A5C2  call      0x489610
0048A5C7  movsx     ecx, ax
0048A5CA  cmp       dword ptr [esp + 8], ecx
0048A5CE  jle       0x48a5db
0048A5D0  cmp       dword ptr [esp + 0xc], 0
0048A5D5  je        0x48a6eb
0048A5DB  movzx     ecx, word ptr [esi + 0x13c]
0048A5E2  cmp       cx, 0x12b
0048A5E7  jle       0x48a5f8
0048A5E9  mov       eax, dword ptr [esi + 0x190]
0048A5EF  test      eax, eax
0048A5F1  je        0x48a5f8
0048A5F3  cmp       eax, 3
0048A5F6  jne       0x48a603
0048A5F8  cmp       cx, 0x12c
0048A5FD  jge       0x48a6eb
0048A603  mov       ecx, dword ptr [esi + 0x758]
0048A609  test      ecx, ecx
0048A60B  jle       0x48a64b
0048A60D  movsx     eax, byte ptr [esi + 0x104]
0048A614  imul      eax, dword ptr [esi + 0x754]
0048A61B  test      eax, eax
0048A61D  jle       0x48a62b
0048A61F  fld       dword ptr [0x85b998]
0048A625  fstp      dword ptr [esi + 0x7e0]
0048A62B  jge       0x48a639
0048A62D  fld       dword ptr [0x85b994]
0048A633  fstp      dword ptr [esi + 0x7e0]
0048A639  test      eax, eax
0048A63B  jne       0x48a649
0048A63D  fld       dword ptr [0x85b990]
0048A643  fstp      dword ptr [esi + 0x7e0]
0048A649  test      ecx, ecx
0048A64B  jge       0x48a689
0048A64D  movsx     eax, byte ptr [esi + 0x104]

; 地面高度
004397F0  push      ecx
004397F1  fld       dword ptr [ecx + 0xec]
004397F7  fstp      dword ptr [esp]
004397FA  fldz      
004397FC  fld       dword ptr [esp]
004397FF  fcom      st(1)
00439801  fnstsw    ax
00439803  fstp      st(1)
00439805  test      ah, 0x41
00439808  jp        0x43981a
0043980A  fstp      st(0)
0043980C  fld       dword ptr [0x8971d8]
00439812  fstp      dword ptr [esp]
00439815  fld       dword ptr [esp]
00439818  pop       ecx
00439819  ret       
0043981A  fadd      qword ptr [0x8677a0]
00439820  call      0x820230
00439825  cmp       eax, 0x500
0043982A  jl        0x43983a
0043982C  fld       dword ptr [0x8985d4]
00439832  fstp      dword ptr [esp]
00439835  fld       dword ptr [esp]
00439838  pop       ecx
00439839  ret       
0043983A  fld       dword ptr [eax*4 + 0x8971d8]
00439841  fstp      dword ptr [esp]
00439844  fld       dword ptr [esp]
00439847  pop       ecx
00439848  ret       
00439849  int3      
0043984A  int3      
0043984B  int3      
0043984C  int3      
0043984D  int3      
0043984E  int3      
0043984F  int3      

; 倒地恢复末帧
004922A6  call      0x438c60
004922AB  test      al, al
004922AD  je        0x4922f9
004922AF  cmp       byte ptr [esi + 0x7cc], 2
004922B6  mov       edx, dword ptr [esi]
004922B8  mov       eax, dword ptr [edx + 8]
004922BB  mov       ecx, esi
004922BD  jne       0x4922e1
004922BF  push      0x2bc
004922C4  call      eax
004922C6  mov       eax, 3
004922CB  mov       word ptr [esi + 0x51c], ax
004922D2  mov       word ptr [esi + 0x520], ax
004922D9  pop       edi
004922DA  pop       esi
004922DB  pop       ebp
004922DC  pop       ebx
004922DD  mov       esp, ebp
004922DF  pop       ebp
004922E0  ret       
004922E1  push      0
004922E3  call      eax
004922E5  cmp       dword ptr [esi + 0x758], 0

; 后跳恢复末帧
0049297D  mov       ecx, esi
0049297F  call      0x438c60
00492984  test      al, al
00492986  je        0x4929a3
00492988  mov       edx, dword ptr [esi]
0049298A  mov       eax, dword ptr [edx + 8]
0049298D  push      0
0049298F  mov       ecx, esi
00492991  call      eax
00492993  fldz      
00492995  fstp      dword ptr [esi + 0xf4]
0049299B  pop       edi
0049299C  pop       esi
0049299D  pop       ebp
0049299E  pop       ebx
0049299F  mov       esp, ebp
004929A1  pop       ebp
004929A2  ret       

; 地面冲刺恢复204
00492E92  mov       ecx, esi
00492E94  call      0x438c60
00492E99  test      al, al
00492E9B  je        0x4a3dcc
00492EA1  mov       edx, dword ptr [esi]
00492EA3  mov       eax, dword ptr [edx + 8]
00492EA6  push      0
00492EA8  mov       ecx, esi
00492EAA  call      eax
00492EAC  mov       byte ptr [esi + 0x49a], 0
00492EB3  pop       edi
00492EB4  pop       esi
00492EB5  pop       ebp
00492EB6  pop       ebx
00492EB7  mov       esp, ebp
00492EB9  pop       ebp
00492EBA  ret       

; 普通蓄力6A收招
00494E12  call      0x438c60
00494E17  test      al, al
00494E19  je        0x494e26
00494E1B  mov       edx, dword ptr [esi]
00494E1D  mov       eax, dword ptr [edx + 8]
00494E20  push      0
00494E22  mov       ecx, esi
00494E24  call      eax
00494E26  cmp       dword ptr [esi + 0x144], 0
00494E2D  jne       0x494e57
00494E2F  cmp       word ptr [esi + 0x142], 0
00494E37  jne       0x494e57
00494E39  cmp       word ptr [esi + 0x140], 0
00494E41  jne       0x494e57
00494E43  cmp       word ptr [esi + 0x13e], bx
00494E4A  jne       0x494e57
00494E4C  mov       edx, dword ptr [esi]
00494E4E  mov       eax, dword ptr [edx + 8]
00494E51  push      0
00494E53  mov       ecx, esi
00494E55  call      eax
00494E57  cmp       word ptr [esi + 0x13e], 0
00494E5F  jne       0x494f89

; JA落地
0049553A  fstp      st(0)
0049553C  mov       ecx, esi
0049553E  fld       dword ptr [esi + 0xf8]
00495544  fsub      dword ptr [esi + 0x100]
0049554A  fstp      dword ptr [esi + 0xf8]
00495550  call      0x487ea0
00495555  test      al, al
00495557  mov       ecx, esi
00495559  jne       0x492ed9
0049555F  call      0x438c60
00495564  test      al, al
00495566  je        0x495573
00495568  mov       edx, dword ptr [esi]
0049556A  mov       eax, dword ptr [edx + 8]
0049556D  push      9
0049556F  mov       ecx, esi
00495571  call      eax
00495573  cmp       word ptr [esi + 0x13e], 0
0049557B  jne       0x4a3dcc
00495581  cmp       word ptr [esi + 0x140], 2
00495589  jne       0x4a3dcc
0049558F  cmp       word ptr [esi + 0x142], 0
00495597  jne       0x4a3dcc

; J6A落地和收招
00495628  fstp      st(0)
0049562A  mov       ecx, esi
0049562C  fld       dword ptr [esi + 0xf8]
00495632  fsub      dword ptr [esi + 0x100]
00495638  fstp      dword ptr [esi + 0xf8]
0049563E  call      0x487ea0
00495643  test      al, al
00495645  je        0x495657
00495647  mov       eax, dword ptr [esi]
00495649  mov       edx, dword ptr [eax + 8]
0049564C  push      0xa
0049564E  mov       ecx, esi
00495650  call      edx
00495652  jmp       0x491102
00495657  mov       edi, 2
0049565C  cmp       word ptr [esi + 0x140], di
00495663  jle       0x49569a
00495665  fld       dword ptr [esi + 0xf4]
0049566B  fsub      qword ptr [0x8677a0]
00495671  fstp      dword ptr [esp + 0x30]
00495675  fld       dword ptr [esp + 0x30]
00495679  fst       dword ptr [esi + 0xf4]
0049567F  fld       dword ptr [0x85bca4]
00495685  fcom      st(1)
00495687  fnstsw    ax
00495689  fstp      st(1)
0049568B  test      ah, 0x41
0049568E  jne       0x495698
00495690  fstp      dword ptr [esi + 0xf4]
00495696  jmp       0x49569a
00495698  fstp      st(0)
0049569A  mov       ecx, esi
0049569C  call      0x438c60
004956A1  test      al, al
004956A3  je        0x4956b0
004956A5  mov       eax, dword ptr [esi]
004956A7  mov       edx, dword ptr [eax + 8]
004956AA  push      9
004956AC  mov       ecx, esi
004956AE  call      edx

; AAAA收招
00495A60  call      0x438c60
00495A65  test      al, al
00495A67  je        0x495a74
00495A69  mov       edx, dword ptr [esi]
00495A6B  mov       eax, dword ptr [edx + 8]
00495A6E  push      0
00495A70  mov       ecx, esi
00495A72  call      eax
00495A74  cmp       dword ptr [esi + 0x144], 0

; 4A收招
00494C6B  call      0x438c60
00494C70  test      al, al
00494C72  je        0x494c7f
00494C74  mov       edx, dword ptr [esi]
00494C76  mov       eax, dword ptr [edx + 8]
00494C79  push      0
00494C7B  mov       ecx, esi
00494C7D  call      eax

; 2B收招
00496641  mov       ecx, esi
00496643  call      0x438c60
00496648  test      al, al
0049664A  je        0x496656
0049664C  mov       edx, dword ptr [esi]
0049664E  mov       eax, dword ptr [edx + 8]
00496651  push      edi
00496652  mov       ecx, esi
00496654  call      eax

; DC收招
004982C4  call      0x438c60
004982C9  test      al, al
004982CB  je        0x4982d8
004982CD  mov       eax, dword ptr [esi]
004982CF  mov       edx, dword ptr [eax + 8]
004982D2  push      0
004982D4  mov       ecx, esi
004982D6  call      edx

; 技能505收招
00499EF9  call      0x438c60
00499EFE  test      al, al
00499F00  je        0x499f0d
00499F02  mov       eax, dword ptr [esi]
00499F04  mov       edx, dword ptr [eax + 8]
00499F07  push      0
00499F09  mov       ecx, esi
00499F0B  call      edx
00499F0D  cmp       word ptr [esi + 0x13e], di

; 技能530收招
0049EC30  call      0x438c60
0049EC35  test      al, al
0049EC37  je        0x49ec44
0049EC39  mov       edx, dword ptr [esi]
0049EC3B  mov       eax, dword ptr [edx + 8]
0049EC3E  push      0
0049EC40  mov       ecx, esi
0049EC42  call      eax
0049EC44  cmp       dword ptr [esi + 0x144], 0

; 技能531收招
0049ED47  call      0x438c60
0049ED4C  test      al, al
0049ED4E  je        0x49ed5b
0049ED50  mov       eax, dword ptr [esi]
0049ED52  mov       edx, dword ptr [eax + 8]
0049ED55  push      2
0049ED57  mov       ecx, esi
0049ED59  call      edx
0049ED5B  cmp       dword ptr [esi + 0x144], 0

; 技能502转段
00498D53  cmp       word ptr [esi + 0x13e], 3
00498D5B  jne       0x4a3dcc
00498D61  movsx     eax, word ptr [esi + 0x7d6]
00498D68  add       eax, ebp
00498D6A  lea       ecx, [eax + eax*4]
00498D6D  add       ecx, ecx
00498D6F  cmp       dword ptr [esi + 0x144], ecx
00498D75  jle       0x4a3dcc
00498D7B  mov       edx, dword ptr [esi]
00498D7D  mov       eax, dword ptr [edx + 0x14]
00498D80  mov       ecx, esi
00498D82  call      eax
00498D84  pop       edi
00498D85  pop       esi
00498D86  pop       ebp
00498D87  pop       ebx
00498D88  mov       esp, ebp
00498D8A  pop       ebp
00498D8B  ret       
00498D8C  cmp       word ptr [esi + 0x13e], 5
00498D94  fstp      st(0)
00498D96  jne       0x498da4
00498D98  mov       ecx, esi
00498D9A  call      0x487ca0
00498D9F  mov       edx, 1
00498DA4  mov       byte ptr [esi + 0x18c], 0
00498DAB  cmp       word ptr [esi + 0x13e], dx
00498DB2  jg        0x498dc4

; 2026-10-17 ????????????????????????????????

; ???????
004AE6EE  test       ebx, ebx
004AE6F0  jne        0x4ae6fa
004AE6F2  test       edi, edi
004AE6F4  je         0x4ae7c5
004AE6FA  mov        ecx, esi
004AE6FC  call       0x439850
004AE701  cmp        byte ptr [esi + 0x4c4], 0
004AE708  sete       cl
004AE70B  test       cl, al
004AE70D  je         0x4ae762
004AE70F  test       edi, edi
004AE711  je         0x4ae72a
004AE713  cmp        word ptr [esp + 0x10], 0xa
004AE719  jl         0x4ae72a
004AE71B  mov        ecx, esi
004AE71D  call       0x487900
004AE722  test       al, al
004AE724  jne        0x4ae8f9
004AE72A  mov        ecx, esi
004AE72C  call       0x487990
004AE731  test       al, al
004AE733  jne        0x4ae8f9
004AE739  movsx      ebp, word ptr [esp + 0x10]
004AE73E  push       edi
004AE73F  push       ebp
004AE740  mov        ecx, esi
004AE742  call       0x489e90
004AE747  test       al, al
004AE749  jne        0x4ae8f9
004AE74F  push       edi
004AE750  push       ebp
004AE751  mov        ecx, esi
004AE753  call       0x48a220
004AE758  test       al, al
004AE75A  jne        0x4ae8f9
004AE760  jmp        0x4ae7c5

; ???? A ??????
004B06CA  movzx      ecx, word ptr [esi + 0x13c]
004B06D1  cmp        cx, 0x12b
004B06D6  jle        0x4b06e7
004B06D8  mov        eax, dword ptr [esi + 0x190]
004B06DE  test       eax, eax
004B06E0  je         0x4b06e7
004B06E2  cmp        eax, 3
004B06E5  jne        0x4b06f2
004B06E7  cmp        cx, 0x12c
004B06EC  jge        0x4b02da
004B06F2  cmp        dword ptr [esi + 0x758], 0
004B06F9  jl         0x4b0704
004B06FB  cmp        dword ptr [esi + 0x778], 0
004B0702  jge        0x4b0732
004B0704  cmp        dword ptr [esi + 0x754], 0
004B070B  jne        0x4b0732
004B070D  push       0x135
004B0712  mov        ecx, esi
004B0714  call       0x489610
004B0719  cmp        bx, ax
004B071C  jg         0x4b0732
004B071E  fldz       
004B0720  mov        edx, dword ptr [esi]
004B0722  fstp       dword ptr [esi + 0x12c]
004B0728  push       0x135
004B072D  jmp        0x4b03f6
004B0732  cmp        dword ptr [esi + 0x758], 0
004B0739  jg         0x4b0744
004B073B  cmp        dword ptr [esi + 0x778], 0
004B0742  jle        0x4b0769
004B0744  push       0x134
004B0749  mov        ecx, esi
004B074B  call       0x489610
004B0750  cmp        bx, ax
004B0753  jg         0x4b0769
004B0755  fldz       
004B0757  mov        edx, dword ptr [esi]
004B0759  fstp       dword ptr [esi + 0x12c]
004B075F  push       0x134
004B0764  jmp        0x4b03f6
004B0769  cmp        dword ptr [esi + 0x758], 0
004B0770  jne        0x4b07c8
004B0772  movsx      eax, byte ptr [esi + 0x104]
004B0779  mov        ecx, dword ptr [esi + 0x754]
004B077F  imul       ecx, eax
004B0782  test       ecx, ecx
004B0784  jg         0x4b0793
004B0786  mov        edx, dword ptr [esi + 0x774]
004B078C  imul       edx, eax
004B078F  test       edx, edx
004B0791  jle        0x4b07c8
004B0793  push       0x133
004B0798  mov        ecx, esi
004B079A  call       0x489610
004B079F  cmp        bx, ax
004B07A2  jg         0x4b07c8
004B07A4  mov        eax, dword ptr [esi]
004B07A6  fldz       
004B07A8  mov        edx, dword ptr [eax + 8]
004B07AB  fstp       dword ptr [esi + 0x12c]
004B07B1  push       0x133
004B07B6  mov        ecx, esi
004B07B8  call       edx
004B07BA  pop        ebp

; J2A ??????
004957A9  cmp        word ptr [esi + 0x13e], 1
004957B1  jne        0x4a3dcc
004957B7  cmp        dword ptr [esi + 0x144], 0xa
004957BE  jle        0x4a3dcc
004957C4  mov        edx, dword ptr [esi]
004957C6  mov        eax, dword ptr [edx + 0x14]
004957C9  mov        ecx, esi
004957CB  call       eax

; 421 ????????
0049FB0A  cmp        dword ptr [esi + 0x144], 0
0049FB11  jne        0x4a3dcc
0049FB17  cmp        word ptr [esi + 0x142], 0
0049FB1F  jne        0x4a3dcc
0049FB25  cmp        word ptr [esi + 0x140], 0
0049FB2D  jne        0x4a3dcc
0049FB33  cmp        word ptr [esi + 0x13e], 5
0049FB3B  jne        0x4a3dcc
0049FB41  mov        edx, dword ptr [esi]
0049FB43  mov        eax, dword ptr [edx + 8]
0049FB46  push       9
0049FB48  mov        ecx, esi
0049FB4A  call       eax

; 421 C ??????
004A018A  cmp        dword ptr [esi + 0x144], 0
004A0191  jne        0x4a3dcc
004A0197  cmp        word ptr [esi + 0x142], 0
004A019F  jne        0x4a3dcc
004A01A5  cmp        word ptr [esi + 0x140], 0
004A01AD  jne        0x4a3dcc
004A01B3  cmp        word ptr [esi + 0x13e], 5
004A01BB  jne        0x4a3dcc
004A01C1  mov        eax, dword ptr [esi]
004A01C3  mov        edx, dword ptr [eax + 8]
004A01C6  push       9
004A01C8  mov        ecx, esi
004A01CA  call       edx

; ???????
004A04EA  fld        dword ptr [esi + 0xf8]
004A04F0  mov        ecx, esi
004A04F2  fsub       dword ptr [esi + 0x100]
004A04F8  fstp       dword ptr [esi + 0xf8]
004A04FE  call       0x487ea0
004A0503  test       al, al
004A0505  je         0x4a0535
004A0507  mov        edx, dword ptr [esi]
004A0509  mov        eax, dword ptr [edx + 8]
004A050C  push       0xa
004A050E  mov        ecx, esi
004A0510  call       eax
004A0512  mov        ecx, esi
004A0514  call       0x4397f0
004A0519  fstp       dword ptr [esi + 0xf0]
004A051F  mov        ecx, esi
004A0521  call       0x4636b0
004A0526  mov        byte ptr [esi + 0x113], 0xff
004A052D  pop        edi
004A052E  pop        esi
004A052F  pop        ebp
004A0530  pop        ebx
004A0531  mov        esp, ebp
004A0533  pop        ebp
004A0534  ret        
004A0535  mov        al, byte ptr [esi + 0x113]
004A053B  cmp        al, 0xf5
004A053D  jae        0x4a0549
004A053F  add        al, 0xa
004A0541  mov        byte ptr [esi + 0x113], al
004A0547  jmp        0x4a0550
004A0549  mov        byte ptr [esi + 0x113], 0xff
004A0550  mov        ecx, esi
004A0552  call       0x438c60
004A0557  test       al, al
004A0559  je         0x4a0566
004A055B  mov        edx, dword ptr [esi]
004A055D  mov        eax, dword ptr [edx + 8]

; ???????
00494706  mov        ecx, esi
00494708  call       0x438c60
0049470D  test       al, al
0049470F  jne        0x492988

; ??????
00492988  mov        edx, dword ptr [esi]
0049298A  mov        eax, dword ptr [edx + 8]
0049298D  push       0
0049298F  mov        ecx, esi
00492991  call       eax
00492993  fldz       
00492995  fstp       dword ptr [esi + 0xf4]
0049299B  pop        edi
0049299C  pop        esi
0049299D  pop        ebp
0049299E  pop        ebx
0049299F  mov        esp, ebp
004929A1  pop        ebp
004929A2  ret        

; 623 ?????????
004A0ECA  cmp        word ptr [esi + 0x13e], di
004A0ED1  jne        0x4a3dcc
004A0ED7  cmp        word ptr [esi + 0x140], 2
004A0EDF  jne        0x4a3dcc
004A0EE5  mov        al, byte ptr [esi + 0x6ab]
004A0EEB  cmp        al, 2
004A0EED  mov        ecx, edi
004A0EEF  jl         0x4a0ef6
004A0EF1  mov        ecx, 6
004A0EF6  cmp        al, 3
004A0EF8  jl         0x4a0efc
004A0EFA  mov        ecx, ebp
004A0EFC  movsx      edx, word ptr [esi + 0x142]
004A0F03  cmp        edx, ecx
004A0F05  jl         0x4a3dcc
004A0F0B  mov        eax, dword ptr [esi]
004A0F0D  mov        edx, dword ptr [eax + 0x20]
004A0F10  mov        ecx, esi
004A0F12  call       edx

; 623 ??????
004A0C2D  mov        ecx, esi
004A0C2F  call       0x438c60
004A0C34  test       al, al
004A0C36  je         0x4a0c43
004A0C38  mov        eax, dword ptr [esi]
004A0C3A  mov        edx, dword ptr [eax + 8]
004A0C3D  push       0
004A0C3F  mov        ecx, esi
004A0C41  call       edx

; ??? 223???????????? 204?????????? A?
004944A1  add        word ptr [esi + 0x7d0], di
004944A8  movsx      edx, byte ptr [esi + 0x104]
004944AF  imul       edx, dword ptr [esi + 0x754]
004944B6  test       edx, edx
004944B8  movzx      eax, word ptr [esi + 0x7d0]
004944BF  jg         0x4944c7
004944C1  cmp        ax, 0xc
004944C5  jg         0x4944cd
004944C7  cmp        ax, 0x2d
004944CB  jle        0x4944e3
004944CD  mov        eax, dword ptr [esi]
004944CF  mov        edx, dword ptr [eax + 8]
004944D2  push       0xcc
004944D7  mov        ecx, esi
004944D9  call       edx
