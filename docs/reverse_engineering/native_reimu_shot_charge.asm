; f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e
GAME 400 RANGE 00495b05 0049605a
00495b05 mov ecx, esi
00495b07 fstp st(0)
00495b09 call 0x487ca0
00495b0e cmp word ptr [esi + 0x13e], 0
00495b16 jne 0x495b28
00495b18 cmp dword ptr [esi + 0x760], 0
00495b1f jne 0x495b28
00495b21 mov byte ptr [esi + 0x7f4], 0
00495b28 mov ecx, esi
00495b2a call 0x438c60
00495b2f test al, al
00495b31 je 0x495b3e
00495b33 mov edx, dword ptr [esi]
00495b35 mov eax, dword ptr [edx + 8]
00495b38 push 0
00495b3a mov ecx, esi
00495b3c call eax
00495b3e mov eax, dword ptr [esi + 0x144]
00495b44 test eax, eax
00495b46 jne 0x495bd9
00495b4c cmp word ptr [esi + 0x142], ax
00495b53 jne 0x495bd9
00495b59 cmp word ptr [esi + 0x140], ax
00495b60 jne 0x495bd9
00495b62 cmp word ptr [esi + 0x13e], 1
00495b6a jne 0x495bd9
00495b6c cmp byte ptr [esi + 0x7f4], 1
00495b73 jne 0x495bd9
00495b75 mov edx, dword ptr [esi]
00495b77 mov eax, dword ptr [edx + 0xc]
00495b7a push 4
00495b7c mov ecx, esi
00495b7e call eax
00495b80 fld dword ptr [esi + 0xf0]
00495b86 movzx eax, byte ptr [esi + 0x104]
00495b8d fadd qword ptr [0x85bc18]
00495b93 push 1
00495b95 push eax
00495b96 movsx eax, al
00495b99 fstp dword ptr [esp + 0x1c]
00495b9d fld dword ptr [esp + 0x1c]
00495ba1 mov ecx, eax
00495ba3 shl ecx, 6
00495ba6 sub esp, 8
00495ba9 add ecx, eax
00495bab mov dword ptr [esp + 0x24], ecx
00495baf fstp dword ptr [esp + 4]
00495bb3 mov ecx, esi
00495bb5 fild dword ptr [esp + 0x24]
00495bb9 fadd dword ptr [esi + 0xec]
00495bbf fstp dword ptr [esp + 0x24]
00495bc3 fld dword ptr [esp + 0x24]
00495bc7 fstp dword ptr [esp]
00495bca push 0x3e
00495bcc call 0x438ce0
00495bd1 pop edi
00495bd2 pop esi
00495bd3 pop ebp
00495bd4 pop ebx
00495bd5 mov esp, ebp
00495bd7 pop ebp
00495bd8 ret 
00495bd9 test eax, eax
00495bdb mov edi, 0xffffffe2
00495be0 lea ebx, [edi + 0x3c]
00495be3 jne 0x495cb3
00495be9 cmp word ptr [esi + 0x142], ax
00495bf0 jne 0x495cb3
00495bf6 cmp word ptr [esi + 0x140], ax
00495bfd jne 0x495cb3
00495c03 cmp word ptr [esi + 0x13e], 2
00495c0b jne 0x495cd5
00495c11 fld dword ptr [0x85bc14]
00495c17 sub esp, 8
00495c1a fstp dword ptr [esp + 4]
00495c1e mov ecx, esi
00495c20 fld dword ptr [0x85bc10]
00495c26 fstp dword ptr [esp]
00495c29 call 0x4877c0
00495c2e mov eax, dword ptr [esi + 0x170]
00495c34 movsx edx, byte ptr [esi + 0x104]
00495c3b fld dword ptr [eax + 0xec]
00495c41 fsub dword ptr [esi + 0xec]
00495c47 mov dword ptr [esp + 0x14], edx
00495c4b sub esp, 8
00495c4e fild dword ptr [esp + 0x1c]
00495c52 fmulp st(1)
00495c54 fstp dword ptr [esp + 0x1c]
00495c58 fld dword ptr [esp + 0x1c]
00495c5c fstp dword ptr [esp + 4]
00495c60 fld dword ptr [eax + 0xf0]
00495c66 fsub dword ptr [esi + 0xf0]
00495c6c fstp dword ptr [esp + 0x1c]
00495c70 fld dword ptr [esp + 0x1c]
00495c74 fstp dword ptr [esp]
00495c77 call 0x409760
00495c7c add esp, 8
00495c7f call 0x820230
00495c84 neg ax
00495c87 cmp ax, di
00495c8a mov word ptr [esi + 0x7d4], ax
00495c91 jge 0x495c9a
00495c93 mov word ptr [esi + 0x7d4], di
00495c9a cmp word ptr [esi + 0x7d4], bx
00495ca1 jle 0x495caa
00495ca3 mov word ptr [esi + 0x7d4], bx
00495caa mov word ptr [esi + 0x7d0], 1
00495cb3 cmp word ptr [esi + 0x13e], 2
00495cbb jne 0x495cd5
00495cbd mov ebp, 0xf
00495cc2 cmp dword ptr [esi + 0x144], ebp
00495cc8 jle 0x495cda
00495cca mov eax, dword ptr [esi]
00495ccc mov edx, dword ptr [eax + 0x14]
00495ccf mov ecx, esi
00495cd1 call edx
00495cd3 jmp 0x495cda
00495cd5 mov ebp, 0xf
00495cda cmp dword ptr [esi + 0x144], 0
00495ce1 jne 0x495d0c
00495ce3 cmp word ptr [esi + 0x142], 0
00495ceb jne 0x495d0c
00495ced cmp word ptr [esi + 0x140], 0
00495cf5 jne 0x495d0c
00495cf7 cmp word ptr [esi + 0x13e], 4
00495cff jne 0x495d27
00495d01 mov eax, dword ptr [esi]
00495d03 mov edx, dword ptr [eax + 8]
00495d06 push 0
00495d08 mov ecx, esi
00495d0a call edx
00495d0c cmp word ptr [esi + 0x13e], 4
00495d14 jne 0x495d27
00495d16 cmp dword ptr [esi + 0x144], ebp
00495d1c jle 0x495d27
00495d1e mov eax, dword ptr [esi]
00495d20 mov edx, dword ptr [eax + 0x14]
00495d23 mov ecx, esi
00495d25 call edx
00495d27 cmp dword ptr [esi + 0x144], 0
00495d2e jne 0x495e00
00495d34 cmp word ptr [esi + 0x142], 0
00495d3c jne 0x495e00
00495d42 cmp word ptr [esi + 0x140], 0
00495d4a jne 0x495e00
00495d50 cmp word ptr [esi + 0x13e], 6
00495d58 jne 0x495e1b
00495d5e fld dword ptr [0x85bc14]
00495d64 sub esp, 8
00495d67 fstp dword ptr [esp + 4]
00495d6b mov ecx, esi
00495d6d fld dword ptr [0x85bc10]
00495d73 fstp dword ptr [esp]
00495d76 call 0x4877c0
00495d7b mov eax, dword ptr [esi + 0x170]
00495d81 movsx ecx, byte ptr [esi + 0x104]
00495d88 fld dword ptr [eax + 0xec]
00495d8e fsub dword ptr [esi + 0xec]
00495d94 mov dword ptr [esp + 0x14], ecx
00495d98 sub esp, 8
00495d9b fild dword ptr [esp + 0x1c]
00495d9f fmulp st(1)
00495da1 fstp dword ptr [esp + 0x1c]
00495da5 fld dword ptr [esp + 0x1c]
00495da9 fstp dword ptr [esp + 4]
00495dad fld dword ptr [eax + 0xf0]
00495db3 fsub dword ptr [esi + 0xf0]
00495db9 fstp dword ptr [esp + 0x1c]
00495dbd fld dword ptr [esp + 0x1c]
00495dc1 fstp dword ptr [esp]
00495dc4 call 0x409760
00495dc9 add esp, 8
00495dcc call 0x820230
00495dd1 neg ax
00495dd4 cmp ax, di
00495dd7 mov word ptr [esi + 0x7d4], ax
00495dde jge 0x495de7
00495de0 mov word ptr [esi + 0x7d4], di
00495de7 cmp word ptr [esi + 0x7d4], bx
00495dee jle 0x495df7
00495df0 mov word ptr [esi + 0x7d4], bx
00495df7 mov word ptr [esi + 0x7d0], 1
00495e00 cmp word ptr [esi + 0x13e], 6
00495e08 jne 0x495e1b
00495e0a cmp dword ptr [esi + 0x144], ebp
00495e10 jle 0x495e1b
00495e12 mov edx, dword ptr [esi]
00495e14 mov eax, dword ptr [edx + 0x14]
00495e17 mov ecx, esi
00495e19 call eax
00495e1b movzx eax, word ptr [esi + 0x7d0]
00495e22 test ax, ax
00495e25 jle 0x4a3dcc
00495e2b movsx eax, ax
00495e2e cdq 
00495e2f mov ecx, 3
00495e34 idiv ecx
00495e36 cmp byte ptr [esi + 0x7f4], 0
00495e3d jne 0x495f18
00495e43 cmp edx, 1
00495e46 jne 0x49604a
00495e4c cmp word ptr [esi + 0x7d2], 5
00495e54 jge 0x49604a
00495e5a mov dword ptr [esi + 0x190], edx
00495e60 cmp word ptr [esi + 0x7d2], 0
00495e68 jne 0x495e78
00495e6a push 0x2d
00495e6c push 0xc8
00495e71 mov ecx, esi
00495e73 call 0x47a9e0
00495e78 movsx eax, word ptr [esi + 0x7d2]
00495e7f sub eax, 2
00495e82 lea edx, [eax + eax*4]
00495e85 mov dword ptr [esp + 0x14], edx
00495e89 push 0xa
00495e8b mov ecx, esi
00495e8d fild dword ptr [esp + 0x18]
00495e91 fadd dword ptr [esi + 0x7f0]
00495e97 fstp dword ptr [esp + 0x598]
00495e9e fld dword ptr [0x85b3b0]
00495ea4 fstp dword ptr [esp + 0x59c]
00495eab fldz 
00495ead fstp dword ptr [esp + 0x5a0]
00495eb4 call 0x487870
00495eb9 fld dword ptr [esi + 0xf0]
00495ebf movzx eax, byte ptr [esi + 0x104]
00495ec6 fadd qword ptr [0x85bc08]
00495ecc movsx edx, al
00495ecf push 3
00495ed1 imul edx, edx, 0x72
00495ed4 fstp dword ptr [esp + 0x18]
00495ed8 fld dword ptr [esp + 0x18]
00495edc lea ecx, [esp + 0x598]
00495ee3 push ecx
00495ee4 push 1
00495ee6 push eax
00495ee7 sub esp, 8
00495eea mov dword ptr [esp + 0x2c], edx
00495eee mov ecx, esi
00495ef0 fstp dword ptr [esp + 4]
00495ef4 fild dword ptr [esp + 0x2c]
00495ef8 fadd dword ptr [esi + 0xec]
00495efe fstp dword ptr [esp + 0x2c]
00495f02 fld dword ptr [esp + 0x2c]
00495f06 fstp dword ptr [esp]
00495f09 push 0x320
00495f0e call 0x46eb30
00495f13 jmp 0x496039
00495f18 cmp edx, 1
00495f1b jne 0x49604a
00495f21 cmp word ptr [esi + 0x7d2], 5
00495f29 jge 0x49604a
00495f2f mov dword ptr [esi + 0x190], edx
00495f35 cmp word ptr [esi + 0x7d2], 0
00495f3d jne 0x495f4d
00495f3f push 0x2d
00495f41 push 0xc8
00495f46 mov ecx, esi
00495f48 call 0x47a9e0
00495f4d movsx eax, word ptr [esi + 0x7d2]
00495f54 sub eax, 2
00495f57 lea edx, [eax + eax*4]
00495f5a mov dword ptr [esp + 0x14], edx
00495f5e push 0xa
00495f60 mov ecx, esi
00495f62 fild dword ptr [esp + 0x18]
00495f66 fadd dword ptr [esi + 0x7f0]
00495f6c fstp dword ptr [esp + 0x324]
00495f73 fld dword ptr [0x85b3b0]
00495f79 fstp dword ptr [esp + 0x328]
00495f80 fldz 
00495f82 fstp dword ptr [esp + 0x32c]
00495f89 call 0x487870
00495f8e lea edi, [esi + 4]
00495f91 mov ebp, 2
00495f96 push ebx
00495f97 push -0x1e
00495f99 mov ecx, edi
00495f9b call 0x438c40
00495fa0 mov dword ptr [esp + 0x14], eax
00495fa4 fild dword ptr [esp + 0x14]
00495fa8 push 5
00495faa push 0
00495fac mov ecx, edi
00495fae fadd dword ptr [esi + 0x7f0]
00495fb4 fstp dword ptr [esp + 0x328]
00495fbb call 0x438c40
00495fc0 mov ecx, 0xf
00495fc5 sub ecx, eax
00495fc7 mov dword ptr [esp + 0x14], ecx
00495fcb fild dword ptr [esp + 0x14]
00495fcf push 3
00495fd1 lea edx, [esp + 0x324]
00495fd8 push edx
00495fd9 fstp dword ptr [esp + 0x32c]
00495fe0 movzx eax, byte ptr [esi + 0x104]
00495fe7 fld dword ptr [esi + 0xf0]
00495fed push 1
00495fef fadd qword ptr [0x85bc08]
00495ff5 push eax
00495ff6 movsx eax, al
00495ff9 fstp dword ptr [esp + 0x24]
00495ffd fld dword ptr [esp + 0x24]
00496001 imul eax, eax, 0x72
00496004 sub esp, 8
00496007 mov dword ptr [esp + 0x2c], eax
0049600b mov ecx, esi
0049600d fstp dword ptr [esp + 4]
00496011 fild dword ptr [esp + 0x2c]
00496015 fadd dword ptr [esi + 0xec]
0049601b fstp dword ptr [esp + 0x2c]
0049601f fld dword ptr [esp + 0x2c]
00496023 fstp dword ptr [esp]
00496026 push 0x320
0049602b call 0x46eb30
00496030 sub ebp, 1
00496033 jne 0x495f96
00496039 push 0
0049603b mov ecx, esi
0049603d call 0x464980
00496042 add word ptr [esi + 0x7d2], 1
0049604a add word ptr [esi + 0x7d0], 1
00496052 pop edi
00496053 pop esi
00496054 pop ebp
00496055 pop ebx
00496056 mov esp, ebp
00496058 pop ebp
00496059 ret 
GAME 401 RANGE 0049605a 004965d7
0049605a mov ecx, esi
0049605c fstp st(0)
0049605e call 0x487ca0
00496063 cmp word ptr [esi + 0x13e], 0
0049606b jne 0x49607d
0049606d cmp dword ptr [esi + 0x760], 0
00496074 jne 0x49607d
00496076 mov byte ptr [esi + 0x7f4], 0
0049607d mov ecx, esi
0049607f call 0x438c60
00496084 test al, al
00496086 je 0x496093
00496088 mov edx, dword ptr [esi]
0049608a mov eax, dword ptr [edx + 8]
0049608d push 0
0049608f mov ecx, esi
00496091 call eax
00496093 mov eax, dword ptr [esi + 0x144]
00496099 test eax, eax
0049609b jne 0x496131
004960a1 cmp word ptr [esi + 0x142], ax
004960a8 jne 0x496131
004960ae cmp word ptr [esi + 0x140], ax
004960b5 jne 0x496131
004960b7 mov ebp, 1
004960bc cmp word ptr [esi + 0x13e], bp
004960c3 jne 0x496136
004960c5 cmp byte ptr [esi + 0x7f4], 1
004960cc jne 0x496136
004960ce mov edx, dword ptr [esi]
004960d0 mov eax, dword ptr [edx + 0xc]
004960d3 push 4
004960d5 mov ecx, esi
004960d7 call eax
004960d9 fld dword ptr [esi + 0xf0]
004960df movzx eax, byte ptr [esi + 0x104]
004960e6 fadd qword ptr [0x85bc18]
004960ec push ebp
004960ed push eax
004960ee movsx eax, al
004960f1 fstp dword ptr [esp + 0x1c]
004960f5 fld dword ptr [esp + 0x1c]
004960f9 mov ecx, eax
004960fb shl ecx, 6
004960fe sub esp, 8
00496101 add ecx, eax
00496103 mov dword ptr [esp + 0x24], ecx
00496107 fstp dword ptr [esp + 4]
0049610b mov ecx, esi
0049610d fild dword ptr [esp + 0x24]
00496111 fadd dword ptr [esi + 0xec]
00496117 fstp dword ptr [esp + 0x24]
0049611b fld dword ptr [esp + 0x24]
0049611f fstp dword ptr [esp]
00496122 push 0x3e
00496124 call 0x438ce0
00496129 pop edi
0049612a pop esi
0049612b pop ebp
0049612c pop ebx
0049612d mov esp, ebp
0049612f pop ebp
00496130 ret 
00496131 mov ebp, 1
00496136 test eax, eax
00496138 mov edi, 0xffffffd8
0049613d jne 0x49620e
00496143 cmp word ptr [esi + 0x142], ax
0049614a jne 0x49620e
00496150 cmp word ptr [esi + 0x140], ax
00496157 jne 0x49620e
0049615d cmp word ptr [esi + 0x13e], 2
00496165 jne 0x496230
0049616b mov eax, dword ptr [esi + 0x170]
00496171 movsx edx, byte ptr [esi + 0x104]
00496178 fld dword ptr [eax + 0xec]
0049617e fsub dword ptr [esi + 0xec]
00496184 mov dword ptr [esp + 0x14], edx
00496188 sub esp, 8
0049618b fild dword ptr [esp + 0x1c]
0049618f fmulp st(1)
00496191 fstp dword ptr [esp + 0x1c]
00496195 fld dword ptr [esp + 0x1c]
00496199 fstp dword ptr [esp + 4]
0049619d fld dword ptr [eax + 0xf0]
004961a3 fsub dword ptr [esi + 0xf0]
004961a9 fstp dword ptr [esp + 0x1c]
004961ad fld dword ptr [esp + 0x1c]
004961b1 fstp dword ptr [esp]
004961b4 call 0x409760
004961b9 add esp, 8
004961bc call 0x820230
004961c1 neg ax
004961c4 cmp ax, 0xffc4
004961c8 mov word ptr [esi + 0x7d4], ax
004961cf jge 0x4961da
004961d1 mov word ptr [esi + 0x7d4], 0xffc4
004961da cmp word ptr [esi + 0x7d4], di
004961e1 jle 0x4961ea
004961e3 mov word ptr [esi + 0x7d4], di
004961ea fld dword ptr [0x85bc00]
004961f0 sub esp, 8
004961f3 fstp dword ptr [esp + 4]
004961f7 mov ecx, esi
004961f9 fld dword ptr [0x85bc14]
004961ff fstp dword ptr [esp]
00496202 call 0x4877c0
00496207 mov word ptr [esi + 0x7d0], bp
0049620e cmp word ptr [esi + 0x13e], 2
00496216 jne 0x496230
00496218 mov ebx, 0xf
0049621d cmp dword ptr [esi + 0x144], ebx
00496223 jle 0x496235
00496225 mov eax, dword ptr [esi]
00496227 mov edx, dword ptr [eax + 0x14]
0049622a mov ecx, esi
0049622c call edx
0049622e jmp 0x496235
00496230 mov ebx, 0xf
00496235 cmp dword ptr [esi + 0x144], 0
0049623c jne 0x496267
0049623e cmp word ptr [esi + 0x142], 0
00496246 jne 0x496267
00496248 cmp word ptr [esi + 0x140], 0
00496250 jne 0x496267
00496252 cmp word ptr [esi + 0x13e], 4
0049625a jne 0x496282
0049625c mov eax, dword ptr [esi]
0049625e mov edx, dword ptr [eax + 8]
00496261 push 0
00496263 mov ecx, esi
00496265 call edx
00496267 cmp word ptr [esi + 0x13e], 4
0049626f jne 0x496282
00496271 cmp dword ptr [esi + 0x144], ebx
00496277 jle 0x496282
00496279 mov eax, dword ptr [esi]
0049627b mov edx, dword ptr [eax + 0x14]
0049627e mov ecx, esi
00496280 call edx
00496282 cmp dword ptr [esi + 0x144], 0
00496289 jne 0x49635c
0049628f cmp word ptr [esi + 0x142], 0
00496297 jne 0x49635c
0049629d cmp word ptr [esi + 0x140], 0
004962a5 jne 0x49635c
004962ab cmp word ptr [esi + 0x13e], 6
004962b3 jne 0x496377
004962b9 mov eax, dword ptr [esi + 0x170]
004962bf movsx ecx, byte ptr [esi + 0x104]
004962c6 fld dword ptr [eax + 0xec]
004962cc fsub dword ptr [esi + 0xec]
004962d2 mov dword ptr [esp + 0x14], ecx
004962d6 sub esp, 8
004962d9 fild dword ptr [esp + 0x1c]
004962dd fmulp st(1)
004962df fstp dword ptr [esp + 0x1c]
004962e3 fld dword ptr [esp + 0x1c]
004962e7 fstp dword ptr [esp + 4]
004962eb fld dword ptr [eax + 0xf0]
004962f1 fsub dword ptr [esi + 0xf0]
004962f7 fstp dword ptr [esp + 0x1c]
004962fb fld dword ptr [esp + 0x1c]
004962ff fstp dword ptr [esp]
00496302 call 0x409760
00496307 add esp, 8
0049630a call 0x820230
0049630f neg ax
00496312 cmp ax, 0xffc4
00496316 mov word ptr [esi + 0x7d4], ax
0049631d jge 0x496328
0049631f mov word ptr [esi + 0x7d4], 0xffc4
00496328 cmp word ptr [esi + 0x7d4], di
0049632f jle 0x496338
00496331 mov word ptr [esi + 0x7d4], di
00496338 fld dword ptr [0x85bc00]
0049633e sub esp, 8
00496341 fstp dword ptr [esp + 4]
00496345 mov ecx, esi
00496347 fld dword ptr [0x85bc14]
0049634d fstp dword ptr [esp]
00496350 call 0x4877c0
00496355 mov word ptr [esi + 0x7d0], bp
0049635c cmp word ptr [esi + 0x13e], 6
00496364 jne 0x496377
00496366 cmp dword ptr [esi + 0x144], ebx
0049636c jle 0x496377
0049636e mov edx, dword ptr [esi]
00496370 mov eax, dword ptr [edx + 0x14]
00496373 mov ecx, esi
00496375 call eax
00496377 movzx eax, word ptr [esi + 0x7d0]
0049637e test ax, ax
00496381 jle 0x4a3dcc
00496387 movsx eax, ax
0049638a cdq 
0049638b mov ecx, 3
00496390 idiv ecx
00496392 cmp byte ptr [esi + 0x7f4], 0
00496399 jne 0x49648c
0049639f cmp edx, ebp
004963a1 jne 0x4965c8
004963a7 cmp word ptr [esi + 0x7d2], 5
004963af jge 0x4965c8
004963b5 mov dword ptr [esi + 0x190], ebp
004963bb cmp word ptr [esi + 0x7d2], 0
004963c3 jne 0x4963d3
004963c5 push 0x2d
004963c7 push 0xc8
004963cc mov ecx, esi
004963ce call 0x47a9e0
004963d3 push 0xa
004963d5 mov ecx, esi
004963d7 call 0x487870
004963dc movsx eax, word ptr [esi + 0x7d2]
004963e3 sub eax, 2
004963e6 lea edx, [eax + eax*4]
004963e9 mov dword ptr [esp + 0x14], edx
004963ed push 3
004963ef lea ecx, [esp + 0x544]
004963f6 fild dword ptr [esp + 0x18]
004963fa push ecx
004963fb push ebp
004963fc mov ecx, esi
004963fe fadd dword ptr [esi + 0x7f0]
00496404 fstp dword ptr [esp + 0x54c]
0049640b fld dword ptr [0x85b3b0]
00496411 fstp dword ptr [esp + 0x550]
00496418 fldz 
0049641a fstp dword ptr [esp + 0x554]
00496421 movzx eax, byte ptr [esi + 0x104]
00496428 fld dword ptr [esi + 0xf0]
0049642e fadd qword ptr [0x85bbf8]
00496434 movsx edx, al
00496437 imul edx, edx, 0x5a
0049643a fstp dword ptr [esp + 0x20]
0049643e fld dword ptr [esp + 0x20]
00496442 push eax
00496443 sub esp, 8
00496446 mov dword ptr [esp + 0x2c], edx
0049644a fstp dword ptr [esp + 4]
0049644e fild dword ptr [esp + 0x2c]
00496452 fadd dword ptr [esi + 0xec]
00496458 fstp dword ptr [esp + 0x2c]
0049645c fld dword ptr [esp + 0x2c]
00496460 fstp dword ptr [esp]
00496463 push 0x320
00496468 call 0x46eb30
0049646d push 0
0049646f mov ecx, esi
00496471 call 0x464980
00496476 add word ptr [esi + 0x7d2], bp
0049647d add word ptr [esi + 0x7d0], bp
00496484 pop edi
00496485 pop esi
00496486 pop ebp
00496487 pop ebx
00496488 mov esp, ebp
0049648a pop ebp
0049648b ret 
0049648c cmp edx, ebp
0049648e jne 0x4965c8
00496494 cmp word ptr [esi + 0x7d2], 5
0049649c jge 0x4965c8
004964a2 mov dword ptr [esi + 0x190], ebp
004964a8 cmp word ptr [esi + 0x7d2], 0
004964b0 jne 0x4964c0
004964b2 push 0x2d
004964b4 push 0xc8
004964b9 mov ecx, esi
004964bb call 0x47a9e0
004964c0 push 0xa
004964c2 mov ecx, esi
004964c4 call 0x487870
004964c9 movsx eax, word ptr [esi + 0x7d2]
004964d0 sub eax, 2
004964d3 lea edx, [eax + eax*4]
004964d6 mov dword ptr [esp + 0x14], edx
004964da lea edi, [esi + 4]
004964dd mov ebp, 2
004964e2 fild dword ptr [esp + 0x14]
004964e6 mov ebx, 0x1e
004964eb fadd dword ptr [esi + 0x7f0]
004964f1 fstp dword ptr [esp + 0x2a0]
004964f8 fld dword ptr [0x85b3b0]
004964fe fstp dword ptr [esp + 0x2a4]
00496505 fldz 
00496507 fstp dword ptr [esp + 0x2a8]
0049650e mov edi, edi
00496510 push ebx
00496511 push -0x1e
00496513 mov ecx, edi
00496515 call 0x438c40
0049651a mov dword ptr [esp + 0x14], eax
0049651e fild dword ptr [esp + 0x14]
00496522 push 5
00496524 push 0
00496526 mov ecx, edi
00496528 fadd dword ptr [esi + 0x7f0]
0049652e fstp dword ptr [esp + 0x2a8]
00496535 call 0x438c40
0049653a mov ecx, 0xf
0049653f sub ecx, eax
00496541 mov dword ptr [esp + 0x14], ecx
00496545 fild dword ptr [esp + 0x14]
00496549 push 3
0049654b lea edx, [esp + 0x2a4]
00496552 push edx
00496553 fstp dword ptr [esp + 0x2ac]
0049655a movzx eax, byte ptr [esi + 0x104]
00496561 fld dword ptr [esi + 0xf0]
00496567 push 1
00496569 fadd qword ptr [0x85bbf8]
0049656f push eax
00496570 movsx eax, al
00496573 fstp dword ptr [esp + 0x24]
00496577 fld dword ptr [esp + 0x24]
0049657b imul eax, eax, 0x5a
0049657e sub esp, 8
00496581 mov dword ptr [esp + 0x2c], eax
00496585 mov ecx, esi
00496587 fstp dword ptr [esp + 4]
0049658b fild dword ptr [esp + 0x2c]
0049658f fadd dword ptr [esi + 0xec]
00496595 fstp dword ptr [esp + 0x2c]
00496599 fld dword ptr [esp + 0x2c]
0049659d fstp dword ptr [esp]
004965a0 push 0x320
004965a5 call 0x46eb30
004965aa sub ebp, 1
004965ad jne 0x496510
004965b3 push ebp
004965b4 mov ecx, esi
004965b6 call 0x464980
004965bb add word ptr [esi + 0x7d2], 1
004965c3 mov ebp, 1
004965c8 add word ptr [esi + 0x7d0], bp
004965cf pop edi
004965d0 pop esi
004965d1 pop ebp
004965d2 pop ebx
004965d3 mov esp, ebp
004965d5 pop ebp
004965d6 ret 
GAME 404 RANGE 004967b5 00496db0
004967b5 mov ebp, 8
004967ba fstp st(0)
004967bc cmp word ptr [esi + 0x13e], bp
004967c3 jne 0x4967cc
004967c5 mov ecx, esi
004967c7 call 0x487ca0
004967cc fld dword ptr [esi + 0xf8]
004967d2 mov ecx, esi
004967d4 fsub dword ptr [esi + 0x100]
004967da fstp dword ptr [esi + 0xf8]
004967e0 call 0x487ea0
004967e5 test al, al
004967e7 je 0x496828
004967e9 cmp word ptr [esi + 0x13e], bp
004967f0 jge 0x496828
004967f2 mov eax, dword ptr [esi]
004967f4 mov edx, dword ptr [eax + 0xc]
004967f7 push ebp
004967f8 mov ecx, esi
004967fa call edx
004967fc mov ecx, esi
004967fe mov byte ptr [esi + 0x49b], 0
00496805 call 0x4397f0
0049680a fstp dword ptr [esi + 0xf0]
00496810 mov ecx, esi
00496812 call 0x4636b0
00496817 mov word ptr [esi + 0x7d0], 0
00496820 pop edi
00496821 pop esi
00496822 pop ebp
00496823 pop ebx
00496824 mov esp, ebp
00496826 pop ebp
00496827 ret 
00496828 cmp word ptr [esi + 0x13e], 0
00496830 jne 0x496842
00496832 cmp dword ptr [esi + 0x760], 0
00496839 jne 0x496842
0049683b mov byte ptr [esi + 0x7f4], 0
00496842 mov ecx, esi
00496844 call 0x438c60
00496849 test al, al
0049684b je 0x496858
0049684d mov eax, dword ptr [esi]
0049684f mov edx, dword ptr [eax + 8]
00496852 push 0
00496854 mov ecx, esi
00496856 call edx
00496858 mov eax, dword ptr [esi + 0x144]
0049685e test eax, eax
00496860 jne 0x4968ef
00496866 cmp word ptr [esi + 0x142], ax
0049686d jne 0x4968ef
00496873 cmp word ptr [esi + 0x140], ax
0049687a jne 0x4968ef
0049687c cmp word ptr [esi + 0x13e], 1
00496884 jne 0x4968ef
00496886 cmp byte ptr [esi + 0x7f4], 1
0049688d jne 0x4968ef
0049688f mov eax, dword ptr [esi]
00496891 mov edx, dword ptr [eax + 0xc]
00496894 push 4
00496896 mov ecx, esi
00496898 call edx
0049689a fld dword ptr [esi + 0xf0]
004968a0 movzx eax, byte ptr [esi + 0x104]
004968a7 fadd qword ptr [0x85bbf0]
004968ad push 1
004968af push eax
004968b0 movsx eax, al
004968b3 fstp dword ptr [esp + 0x1c]
004968b7 fld dword ptr [esp + 0x1c]
004968bb imul eax, eax, 0x23
004968be sub esp, 8
004968c1 mov dword ptr [esp + 0x24], eax
004968c5 mov ecx, esi
004968c7 fstp dword ptr [esp + 4]
004968cb fld dword ptr [esi + 0xec]
004968d1 fisub dword ptr [esp + 0x24]
004968d5 fstp dword ptr [esp + 0x24]
004968d9 fld dword ptr [esp + 0x24]
004968dd fstp dword ptr [esp]
004968e0 push 0x3e
004968e2 call 0x438ce0
004968e7 pop edi
004968e8 pop esi
004968e9 pop ebp
004968ea pop ebx
004968eb mov esp, ebp
004968ed pop ebp
004968ee ret 
004968ef test eax, eax
004968f1 mov edi, 0xffffffe2
004968f6 lea ebx, [edi + 0x3c]
004968f9 jne 0x4969c9
004968ff cmp word ptr [esi + 0x142], ax
00496906 jne 0x4969c9
0049690c cmp word ptr [esi + 0x140], ax
00496913 jne 0x4969c9
00496919 cmp word ptr [esi + 0x13e], 2
00496921 jne 0x4969f1
00496927 fld dword ptr [0x85bc14]
0049692d sub esp, 8
00496930 fstp dword ptr [esp + 4]
00496934 mov ecx, esi
00496936 fld dword ptr [0x85bc10]
0049693c fstp dword ptr [esp]
0049693f call 0x4877c0
00496944 mov eax, dword ptr [esi + 0x170]
0049694a movsx ecx, byte ptr [esi + 0x104]
00496951 fld dword ptr [eax + 0xec]
00496957 fsub dword ptr [esi + 0xec]
0049695d mov dword ptr [esp + 0x14], ecx
00496961 sub esp, 8
00496964 fild dword ptr [esp + 0x1c]
00496968 fmulp st(1)
0049696a fstp dword ptr [esp + 0x1c]
0049696e fld dword ptr [esp + 0x1c]
00496972 fstp dword ptr [esp + 4]
00496976 fld dword ptr [eax + 0xf0]
0049697c fsub dword ptr [esi + 0xf0]
00496982 fstp dword ptr [esp + 0x1c]
00496986 fld dword ptr [esp + 0x1c]
0049698a fstp dword ptr [esp]
0049698d call 0x409760
00496992 add esp, 8
00496995 call 0x820230
0049699a neg ax
0049699d cmp ax, di
004969a0 mov word ptr [esi + 0x7d4], ax
004969a7 jge 0x4969b0
004969a9 mov word ptr [esi + 0x7d4], di
004969b0 cmp word ptr [esi + 0x7d4], bx
004969b7 jle 0x4969c0
004969b9 mov word ptr [esi + 0x7d4], bx
004969c0 mov word ptr [esi + 0x7d0], 1
004969c9 cmp word ptr [esi + 0x13e], 2
004969d1 jne 0x4969f1
004969d3 cmp dword ptr [esi + 0x144], 0x14
004969da jle 0x4969f1
004969dc mov edx, dword ptr [esi]
004969de mov eax, dword ptr [edx + 0x14]
004969e1 mov ecx, esi
004969e3 call eax
004969e5 fld dword ptr [0x85bc68]
004969eb fstp dword ptr [esi + 0x100]
004969f1 cmp dword ptr [esi + 0x144], 0
004969f8 jne 0x496a23
004969fa cmp word ptr [esi + 0x142], 0
00496a02 jne 0x496a23
00496a04 cmp word ptr [esi + 0x140], 0
00496a0c jne 0x496a23
00496a0e cmp word ptr [esi + 0x13e], 4
00496a16 jne 0x496a3f
00496a18 mov edx, dword ptr [esi]
00496a1a mov eax, dword ptr [edx + 8]
00496a1d push 9
00496a1f mov ecx, esi
00496a21 call eax
00496a23 cmp word ptr [esi + 0x13e], 4
00496a2b jne 0x496a3f
00496a2d cmp dword ptr [esi + 0x144], 0xf
00496a34 jle 0x496a3f
00496a36 mov edx, dword ptr [esi]
00496a38 mov eax, dword ptr [edx + 0x14]
00496a3b mov ecx, esi
00496a3d call eax
00496a3f cmp dword ptr [esi + 0x144], 0
00496a46 jne 0x496b18
00496a4c cmp word ptr [esi + 0x142], 0
00496a54 jne 0x496b18
00496a5a cmp word ptr [esi + 0x140], 0
00496a62 jne 0x496b18
00496a68 cmp word ptr [esi + 0x13e], 6
00496a70 jne 0x496b40
00496a76 fld dword ptr [0x85bc14]
00496a7c sub esp, 8
00496a7f fstp dword ptr [esp + 4]
00496a83 mov ecx, esi
00496a85 fld dword ptr [0x85bc10]
00496a8b fstp dword ptr [esp]
00496a8e call 0x4877c0
00496a93 mov eax, dword ptr [esi + 0x170]
00496a99 movsx ecx, byte ptr [esi + 0x104]
00496aa0 fld dword ptr [eax + 0xec]
00496aa6 fsub dword ptr [esi + 0xec]
00496aac mov dword ptr [esp + 0x14], ecx
00496ab0 sub esp, 8
00496ab3 fild dword ptr [esp + 0x1c]
00496ab7 fmulp st(1)
00496ab9 fstp dword ptr [esp + 0x1c]
00496abd fld dword ptr [esp + 0x1c]
00496ac1 fstp dword ptr [esp + 4]
00496ac5 fld dword ptr [eax + 0xf0]
00496acb fsub dword ptr [esi + 0xf0]
00496ad1 fstp dword ptr [esp + 0x1c]
00496ad5 fld dword ptr [esp + 0x1c]
00496ad9 fstp dword ptr [esp]
00496adc call 0x409760
00496ae1 add esp, 8
00496ae4 call 0x820230
00496ae9 neg ax
00496aec cmp ax, di
00496aef mov word ptr [esi + 0x7d4], ax
00496af6 jge 0x496aff
00496af8 mov word ptr [esi + 0x7d4], di
00496aff cmp word ptr [esi + 0x7d4], bx
00496b06 jle 0x496b0f
00496b08 mov word ptr [esi + 0x7d4], bx
00496b0f mov word ptr [esi + 0x7d0], 1
00496b18 cmp word ptr [esi + 0x13e], 6
00496b20 jne 0x496b40
00496b22 cmp dword ptr [esi + 0x144], 0x14
00496b29 jle 0x496b40
00496b2b mov edx, dword ptr [esi]
00496b2d mov eax, dword ptr [edx + 0x14]
00496b30 mov ecx, esi
00496b32 call eax
00496b34 fld dword ptr [0x85bc68]
00496b3a fstp dword ptr [esi + 0x100]
00496b40 cmp dword ptr [esi + 0x144], 0
00496b47 jne 0x496b71
00496b49 cmp word ptr [esi + 0x142], 0
00496b51 jne 0x496b71
00496b53 cmp word ptr [esi + 0x140], 0
00496b5b jne 0x496b71
00496b5d cmp word ptr [esi + 0x13e], bp
00496b64 jne 0x496b71
00496b66 mov edx, dword ptr [esi]
00496b68 mov eax, dword ptr [edx + 8]
00496b6b push 9
00496b6d mov ecx, esi
00496b6f call eax
00496b71 movzx eax, word ptr [esi + 0x7d0]
00496b78 test ax, ax
00496b7b jle 0x4a3dcc
00496b81 movsx eax, ax
00496b84 cdq 
00496b85 mov ecx, 3
00496b8a idiv ecx
00496b8c cmp byte ptr [esi + 0x7f4], 0
00496b93 jne 0x496c8a
00496b99 cmp edx, 1
00496b9c jne 0x49604a
00496ba2 cmp word ptr [esi + 0x7d2], 5
00496baa jge 0x49604a
00496bb0 mov edi, edx
00496bb2 push 0xa
00496bb4 mov ecx, esi
00496bb6 mov dword ptr [esi + 0x190], edi
00496bbc call 0x487870
00496bc1 cmp word ptr [esi + 0x7d2], 0
00496bc9 jne 0x496bd9
00496bcb push 0x2d
00496bcd push 0xc8
00496bd2 mov ecx, esi
00496bd4 call 0x47a9e0
00496bd9 movsx eax, word ptr [esi + 0x7d2]
00496be0 sub eax, 2
00496be3 lea edx, [eax + eax*4]
00496be6 mov dword ptr [esp + 0x14], edx
00496bea push 3
00496bec lea ecx, [esp + 0x3dc]
00496bf3 fild dword ptr [esp + 0x18]
00496bf7 push ecx
00496bf8 push edi
00496bf9 fadd dword ptr [esi + 0x7f0]
00496bff fstp dword ptr [esp + 0x3e4]
00496c06 fld dword ptr [0x85b3b0]
00496c0c fstp dword ptr [esp + 0x3e8]
00496c13 fldz 
00496c15 fstp dword ptr [esp + 0x3ec]
00496c1c movzx eax, byte ptr [esi + 0x104]
00496c23 fld dword ptr [esi + 0xf0]
00496c29 fadd qword ptr [0x85bbe8]
00496c2f movsx edx, al
00496c32 push eax
00496c33 sub esp, 8
00496c36 imul edx, edx, 0x53
00496c39 fstp dword ptr [esp + 0x2c]
00496c3d fld dword ptr [esp + 0x2c]
00496c41 fstp dword ptr [esp + 4]
00496c45 mov dword ptr [esp + 0x2c], edx
00496c49 fild dword ptr [esp + 0x2c]
00496c4d fadd dword ptr [esi + 0xec]
00496c53 fstp dword ptr [esp + 0x2c]
00496c57 fld dword ptr [esp + 0x2c]
00496c5b fstp dword ptr [esp]
00496c5e push 0x320
00496c63 mov ecx, esi
00496c65 call 0x46eb30
00496c6a push 0
00496c6c mov ecx, esi
00496c6e call 0x464980
00496c73 add word ptr [esi + 0x7d2], di
00496c7a add word ptr [esi + 0x7d0], 1
00496c82 pop edi
00496c83 pop esi
00496c84 pop ebp
00496c85 pop ebx
00496c86 mov esp, ebp
00496c88 pop ebp
00496c89 ret 
00496c8a cmp edx, 1
00496c8d jne 0x49604a
00496c93 cmp word ptr [esi + 0x7d2], 5
00496c9b jge 0x49604a
00496ca1 push 0xa
00496ca3 mov ecx, esi
00496ca5 mov dword ptr [esi + 0x190], edx
00496cab call 0x487870
00496cb0 cmp word ptr [esi + 0x7d2], 0
00496cb8 jne 0x496cc8
00496cba push 0x2d
00496cbc push 0xc8
00496cc1 mov ecx, esi
00496cc3 call 0x47a9e0
00496cc8 movsx eax, word ptr [esi + 0x7d2]
00496ccf sub eax, 2
00496cd2 lea edx, [eax + eax*4]
00496cd5 mov dword ptr [esp + 0x14], edx
00496cd9 lea edi, [esi + 4]
00496cdc mov ebp, 2
00496ce1 fild dword ptr [esp + 0x14]
00496ce5 fadd dword ptr [esi + 0x7f0]
00496ceb fstp dword ptr [esp + 0x2d4]
00496cf2 fld dword ptr [0x85b3b0]
00496cf8 fstp dword ptr [esp + 0x2d8]
00496cff fldz 
00496d01 fstp dword ptr [esp + 0x2dc]
00496d08 push ebx
00496d09 push -0x1e
00496d0b mov ecx, edi
00496d0d call 0x438c40
00496d12 mov dword ptr [esp + 0x14], eax
00496d16 fild dword ptr [esp + 0x14]
00496d1a push 5
00496d1c push 0
00496d1e mov ecx, edi
00496d20 fadd dword ptr [esi + 0x7f0]
00496d26 fstp dword ptr [esp + 0x2dc]
00496d2d call 0x438c40
00496d32 mov ecx, 0xf
00496d37 sub ecx, eax
00496d39 mov dword ptr [esp + 0x14], ecx
00496d3d fild dword ptr [esp + 0x14]
00496d41 push 3
00496d43 lea edx, [esp + 0x2d8]
00496d4a push edx
00496d4b fstp dword ptr [esp + 0x2e0]
00496d52 movzx eax, byte ptr [esi + 0x104]
00496d59 fld dword ptr [esi + 0xf0]
00496d5f push 1
00496d61 fadd qword ptr [0x85bbe8]
00496d67 push eax
00496d68 movsx eax, al
00496d6b fstp dword ptr [esp + 0x24]
00496d6f fld dword ptr [esp + 0x24]
00496d73 imul eax, eax, 0x53
00496d76 sub esp, 8
00496d79 mov dword ptr [esp + 0x2c], eax
00496d7d mov ecx, esi
00496d7f fstp dword ptr [esp + 4]
00496d83 fild dword ptr [esp + 0x2c]
00496d87 fadd dword ptr [esi + 0xec]
00496d8d fstp dword ptr [esp + 0x2c]
00496d91 fld dword ptr [esp + 0x2c]
00496d95 fstp dword ptr [esp]
00496d98 push 0x320
00496d9d call 0x46eb30
00496da2 sub ebp, 1
00496da5 jne 0x496d08
00496dab jmp 0x496039
GAME 406 RANGE 00496db0 0049738e
00496db0 mov ebx, 8
00496db5 fstp st(0)
00496db7 cmp word ptr [esi + 0x13e], bx
00496dbe jne 0x496dc7
00496dc0 mov ecx, esi
00496dc2 call 0x487ca0
00496dc7 fld dword ptr [esi + 0xf8]
00496dcd mov ecx, esi
00496dcf fsub dword ptr [esi + 0x100]
00496dd5 fstp dword ptr [esi + 0xf8]
00496ddb call 0x487ea0
00496de0 test al, al
00496de2 je 0x496e23
00496de4 cmp word ptr [esi + 0x13e], bx
00496deb jge 0x496e23
00496ded mov edx, dword ptr [esi]
00496def mov eax, dword ptr [edx + 0xc]
00496df2 push ebx
00496df3 mov ecx, esi
00496df5 call eax
00496df7 mov ecx, esi
00496df9 mov byte ptr [esi + 0x49b], 0
00496e00 call 0x4397f0
00496e05 fstp dword ptr [esi + 0xf0]
00496e0b mov ecx, esi
00496e0d call 0x4636b0
00496e12 mov word ptr [esi + 0x7d0], 0
00496e1b pop edi
00496e1c pop esi
00496e1d pop ebp
00496e1e pop ebx
00496e1f mov esp, ebp
00496e21 pop ebp
00496e22 ret 
00496e23 cmp word ptr [esi + 0x13e], 0
00496e2b jne 0x496e3d
00496e2d cmp dword ptr [esi + 0x760], 0
00496e34 jne 0x496e3d
00496e36 mov byte ptr [esi + 0x7f4], 0
00496e3d mov ecx, esi
00496e3f call 0x438c60
00496e44 test al, al
00496e46 je 0x496e53
00496e48 mov edx, dword ptr [esi]
00496e4a mov eax, dword ptr [edx + 8]
00496e4d push 0
00496e4f mov ecx, esi
00496e51 call eax
00496e53 mov eax, dword ptr [esi + 0x144]
00496e59 test eax, eax
00496e5b jne 0x496eea
00496e61 cmp word ptr [esi + 0x142], ax
00496e68 jne 0x496eea
00496e6e cmp word ptr [esi + 0x140], ax
00496e75 jne 0x496eea
00496e77 cmp word ptr [esi + 0x13e], 1
00496e7f jne 0x496eea
00496e81 cmp byte ptr [esi + 0x7f4], 1
00496e88 jne 0x496eea
00496e8a movzx eax, byte ptr [esi + 0x104]
00496e91 fld dword ptr [esi + 0xf0]
00496e97 fadd qword ptr [0x85bbf0]
00496e9d movsx ecx, al
00496ea0 imul ecx, ecx, 0x23
00496ea3 fstp dword ptr [esp + 0x14]
00496ea7 fld dword ptr [esp + 0x14]
00496eab push 1
00496ead push eax
00496eae sub esp, 8
00496eb1 mov dword ptr [esp + 0x24], ecx
00496eb5 mov ecx, esi
00496eb7 fstp dword ptr [esp + 4]
00496ebb fld dword ptr [esi + 0xec]
00496ec1 fisub dword ptr [esp + 0x24]
00496ec5 fstp dword ptr [esp + 0x24]
00496ec9 fld dword ptr [esp + 0x24]
00496ecd fstp dword ptr [esp]
00496ed0 push 0x3e
00496ed2 call 0x438ce0
00496ed7 mov edx, dword ptr [esi]
00496ed9 mov eax, dword ptr [edx + 0xc]
00496edc push 4
00496ede mov ecx, esi
00496ee0 call eax
00496ee2 pop edi
00496ee3 pop esi
00496ee4 pop ebp
00496ee5 pop ebx
00496ee6 mov esp, ebp
00496ee8 pop ebp
00496ee9 ret 
00496eea test eax, eax
00496eec mov ebp, 0x3c
00496ef1 lea edi, [ebp - 0x14]
00496ef4 jne 0x496fc4
00496efa cmp word ptr [esi + 0x142], ax
00496f01 jne 0x496fc4
00496f07 cmp word ptr [esi + 0x140], ax
00496f0e jne 0x496fc4
00496f14 cmp word ptr [esi + 0x13e], 2
00496f1c jne 0x496fc4
00496f22 fld dword ptr [0x85bbe4]
00496f28 sub esp, 8
00496f2b fstp dword ptr [esp + 4]
00496f2f mov ecx, esi
00496f31 fld dword ptr [0x85bbe0]
00496f37 fstp dword ptr [esp]
00496f3a call 0x4877c0
00496f3f mov eax, dword ptr [esi + 0x170]
00496f45 movsx ecx, byte ptr [esi + 0x104]
00496f4c fld dword ptr [eax + 0xec]
00496f52 fsub dword ptr [esi + 0xec]
00496f58 mov dword ptr [esp + 0x14], ecx
00496f5c sub esp, 8
00496f5f fild dword ptr [esp + 0x1c]
00496f63 fmulp st(1)
00496f65 fstp dword ptr [esp + 0x1c]
00496f69 fld dword ptr [esp + 0x1c]
00496f6d fstp dword ptr [esp + 4]
00496f71 fld dword ptr [eax + 0xf0]
00496f77 fsub dword ptr [esi + 0xf0]
00496f7d fstp dword ptr [esp + 0x1c]
00496f81 fld dword ptr [esp + 0x1c]
00496f85 fstp dword ptr [esp]
00496f88 call 0x409760
00496f8d add esp, 8
00496f90 call 0x820230
00496f95 neg ax
00496f98 cmp ax, di
00496f9b mov word ptr [esi + 0x7d4], ax
00496fa2 jge 0x496fab
00496fa4 mov word ptr [esi + 0x7d4], di
00496fab cmp word ptr [esi + 0x7d4], bp
00496fb2 jle 0x496fbb
00496fb4 mov word ptr [esi + 0x7d4], bp
00496fbb mov word ptr [esi + 0x7d0], 1
00496fc4 cmp word ptr [esi + 0x13e], 2
00496fcc mov ebp, 0x14
00496fd1 jne 0x496ff0
00496fd3 cmp dword ptr [esi + 0x144], ebp
00496fd9 jle 0x496ff0
00496fdb mov edx, dword ptr [esi]
00496fdd mov eax, dword ptr [edx + 0x14]
00496fe0 mov ecx, esi
00496fe2 call eax
00496fe4 fld dword ptr [0x85bc68]
00496fea fstp dword ptr [esi + 0x100]
00496ff0 cmp dword ptr [esi + 0x144], 0
00496ff7 jne 0x497022
00496ff9 cmp word ptr [esi + 0x142], 0
00497001 jne 0x497022
00497003 cmp word ptr [esi + 0x140], 0
0049700b jne 0x497022
0049700d cmp word ptr [esi + 0x13e], 4
00497015 jne 0x49703e
00497017 mov edx, dword ptr [esi]
00497019 mov eax, dword ptr [edx + 8]
0049701c push 9
0049701e mov ecx, esi
00497020 call eax
00497022 cmp word ptr [esi + 0x13e], 4
0049702a jne 0x49703e
0049702c cmp dword ptr [esi + 0x144], 0xf
00497033 jle 0x49703e
00497035 mov edx, dword ptr [esi]
00497037 mov eax, dword ptr [edx + 0x14]
0049703a mov ecx, esi
0049703c call eax
0049703e cmp dword ptr [esi + 0x144], 0
00497045 jne 0x49711c
0049704b cmp word ptr [esi + 0x142], 0
00497053 jne 0x49711c
00497059 cmp word ptr [esi + 0x140], 0
00497061 jne 0x49711c
00497067 cmp word ptr [esi + 0x13e], 6
0049706f jne 0x497143
00497075 fld dword ptr [0x85bbe4]
0049707b sub esp, 8
0049707e fstp dword ptr [esp + 4]
00497082 mov ecx, esi
00497084 fld dword ptr [0x85bbe0]
0049708a fstp dword ptr [esp]
0049708d call 0x4877c0
00497092 mov eax, dword ptr [esi + 0x170]
00497098 movsx ecx, byte ptr [esi + 0x104]
0049709f fld dword ptr [eax + 0xec]
004970a5 fsub dword ptr [esi + 0xec]
004970ab mov dword ptr [esp + 0x14], ecx
004970af sub esp, 8
004970b2 fild dword ptr [esp + 0x1c]
004970b6 fmulp st(1)
004970b8 fstp dword ptr [esp + 0x1c]
004970bc fld dword ptr [esp + 0x1c]
004970c0 fstp dword ptr [esp + 4]
004970c4 fld dword ptr [eax + 0xf0]
004970ca fsub dword ptr [esi + 0xf0]
004970d0 fstp dword ptr [esp + 0x1c]
004970d4 fld dword ptr [esp + 0x1c]
004970d8 fstp dword ptr [esp]
004970db call 0x409760
004970e0 add esp, 8
004970e3 call 0x820230
004970e8 neg ax
004970eb cmp ax, di
004970ee mov word ptr [esi + 0x7d4], ax
004970f5 jge 0x4970fe
004970f7 mov word ptr [esi + 0x7d4], di
004970fe mov eax, 0x3c
00497103 cmp word ptr [esi + 0x7d4], ax
0049710a jle 0x497113
0049710c mov word ptr [esi + 0x7d4], ax
00497113 mov word ptr [esi + 0x7d0], 1
0049711c cmp word ptr [esi + 0x13e], 6
00497124 jne 0x497143
00497126 cmp dword ptr [esi + 0x144], ebp
0049712c jle 0x497143
0049712e mov edx, dword ptr [esi]
00497130 mov eax, dword ptr [edx + 0x14]
00497133 mov ecx, esi
00497135 call eax
00497137 fld dword ptr [0x85bc68]
0049713d fstp dword ptr [esi + 0x100]
00497143 cmp dword ptr [esi + 0x144], 0
0049714a jne 0x497174
0049714c cmp word ptr [esi + 0x142], 0
00497154 jne 0x497174
00497156 cmp word ptr [esi + 0x140], 0
0049715e jne 0x497174
00497160 cmp word ptr [esi + 0x13e], bx
00497167 jne 0x497174
00497169 mov edx, dword ptr [esi]
0049716b mov eax, dword ptr [edx + 8]
0049716e push 9
00497170 mov ecx, esi
00497172 call eax
00497174 movzx eax, word ptr [esi + 0x7d0]
0049717b test ax, ax
0049717e jle 0x4a3dcc
00497184 movsx eax, ax
00497187 cdq 
00497188 mov ecx, 3
0049718d idiv ecx
0049718f cmp byte ptr [esi + 0x7f4], 0
00497196 jne 0x497263
0049719c cmp edx, 1
0049719f jne 0x49604a
004971a5 cmp word ptr [esi + 0x7d2], 5
004971ad jge 0x49604a
004971b3 mov edi, edx
004971b5 push 0xa
004971b7 mov ecx, esi
004971b9 mov dword ptr [esi + 0x190], edi
004971bf call 0x487870
004971c4 cmp word ptr [esi + 0x7d2], 0
004971cc jne 0x4971dc
004971ce push 0x2d
004971d0 push 0xc8
004971d5 mov ecx, esi
004971d7 call 0x47a9e0
004971dc movsx eax, word ptr [esi + 0x7d2]
004971e3 sub eax, 2
004971e6 lea edx, [eax + eax*4]
004971e9 mov dword ptr [esp + 0x14], edx
004971ed push 3
004971ef lea ecx, [esp + 0x604]
004971f6 fild dword ptr [esp + 0x18]
004971fa push ecx
004971fb push edi
004971fc fadd dword ptr [esi + 0x7f0]
00497202 fstp dword ptr [esp + 0x60c]
00497209 fld dword ptr [0x85b3b0]
0049720f fstp dword ptr [esp + 0x610]
00497216 fldz 
00497218 fstp dword ptr [esp + 0x614]
0049721f movzx eax, byte ptr [esi + 0x104]
00497226 fld dword ptr [esi + 0xf0]
0049722c fadd qword ptr [0x85bbd8]
00497232 movsx edx, al
00497235 push eax
00497236 sub esp, 8
00497239 imul edx, edx, 0x43
0049723c fstp dword ptr [esp + 0x2c]
00497240 fld dword ptr [esp + 0x2c]
00497244 fstp dword ptr [esp + 4]
00497248 mov dword ptr [esp + 0x2c], edx
0049724c fild dword ptr [esp + 0x2c]
00497250 fadd dword ptr [esi + 0xec]
00497256 fstp dword ptr [esp + 0x2c]
0049725a fld dword ptr [esp + 0x2c]
0049725e jmp 0x496c5b
00497263 cmp edx, 1
00497266 jne 0x49604a
0049726c cmp word ptr [esi + 0x7d2], 5
00497274 jge 0x49604a
0049727a push 0xa
0049727c mov ecx, esi
0049727e mov dword ptr [esi + 0x190], edx
00497284 call 0x487870
00497289 cmp word ptr [esi + 0x7d2], 0
00497291 jne 0x4972a1
00497293 push 0x2d
00497295 push 0xc8
0049729a mov ecx, esi
0049729c call 0x47a9e0
004972a1 movsx eax, word ptr [esi + 0x7d2]
004972a8 sub eax, 2
004972ab lea edx, [eax + eax*4]
004972ae mov dword ptr [esp + 0x14], edx
004972b2 lea edi, [esi + 4]
004972b5 mov ebp, 2
004972ba fild dword ptr [esp + 0x14]
004972be mov ebx, 0x1e
004972c3 fadd dword ptr [esi + 0x7f0]
004972c9 fstp dword ptr [esp + 0x338]
004972d0 fld dword ptr [0x85b3b0]
004972d6 fstp dword ptr [esp + 0x33c]
004972dd fldz 
004972df fstp dword ptr [esp + 0x340]
004972e6 push ebx
004972e7 push -0x1e
004972e9 mov ecx, edi
004972eb call 0x438c40
004972f0 mov dword ptr [esp + 0x14], eax
004972f4 fild dword ptr [esp + 0x14]
004972f8 push 5
004972fa push 0
004972fc mov ecx, edi
004972fe fadd dword ptr [esi + 0x7f0]
00497304 fstp dword ptr [esp + 0x340]
0049730b call 0x438c40
00497310 mov ecx, 0xf
00497315 sub ecx, eax
00497317 mov dword ptr [esp + 0x14], ecx
0049731b fild dword ptr [esp + 0x14]
0049731f push 3
00497321 lea edx, [esp + 0x33c]
00497328 push edx
00497329 fstp dword ptr [esp + 0x344]
00497330 movzx eax, byte ptr [esi + 0x104]
00497337 fld dword ptr [esi + 0xf0]
0049733d push 1
0049733f fadd qword ptr [0x85bbd8]
00497345 push eax
00497346 movsx eax, al
00497349 fstp dword ptr [esp + 0x24]
0049734d fld dword ptr [esp + 0x24]
00497351 imul eax, eax, 0x43
00497354 sub esp, 8
00497357 mov dword ptr [esp + 0x2c], eax
0049735b mov ecx, esi
0049735d fstp dword ptr [esp + 4]
00497361 fild dword ptr [esp + 0x2c]
00497365 fadd dword ptr [esi + 0xec]
0049736b fstp dword ptr [esp + 0x2c]
0049736f fld dword ptr [esp + 0x2c]
00497373 fstp dword ptr [esp]
00497376 push 0x320
0049737b call 0x46eb30
00497380 sub ebp, 1
00497383 jne 0x4972e6
00497389 jmp 0x496039
GAME 410 RANGE 004974f8 004978c9
004974f8 mov ecx, esi
004974fa fstp st(0)
004974fc call 0x487ca0
00497501 cmp dword ptr [esi + 0x764], 0
00497508 jne 0x497511
0049750a mov byte ptr [esi + 0x7f4], 0
00497511 mov ecx, esi
00497513 call 0x438c60
00497518 test al, al
0049751a je 0x497527
0049751c mov edx, dword ptr [esi]
0049751e mov eax, dword ptr [edx + 8]
00497521 push 0
00497523 mov ecx, esi
00497525 call eax
00497527 cmp dword ptr [esi + 0x144], 0
0049752e jne 0x497565
00497530 cmp word ptr [esi + 0x142], 0
00497538 jne 0x497565
0049753a cmp word ptr [esi + 0x140], 0
00497542 jne 0x497565
00497544 mov ebp, 1
00497549 cmp word ptr [esi + 0x13e], bp
00497550 jne 0x49756a
00497552 mov edx, dword ptr [esi]
00497554 mov eax, dword ptr [edx + 8]
00497557 push 0
00497559 mov ecx, esi
0049755b call eax
0049755d pop edi
0049755e pop esi
0049755f pop ebp
00497560 pop ebx
00497561 mov esp, ebp
00497563 pop ebp
00497564 ret 
00497565 mov ebp, 1
0049756a cmp word ptr [esi + 0x13e], 0
00497572 mov edi, 0xfffffff6
00497577 jne 0x49774d
0049757d movzx eax, word ptr [esi + 0x142]
00497584 test ax, ax
00497587 jne 0x49774d
0049758d cmp word ptr [esi + 0x140], 6
00497595 jne 0x4975fc
00497597 cmp byte ptr [esi + 0x7f4], al
0049759d je 0x4975fc
0049759f movzx eax, byte ptr [esi + 0x104]
004975a6 fld dword ptr [esi + 0xf0]
004975ac fadd qword ptr [0x85bbd0]
004975b2 push ebp
004975b3 movsx ecx, al
004975b6 fstp dword ptr [esp + 0x18]
004975ba fld dword ptr [esp + 0x18]
004975be push eax
004975bf sub esp, 8
004975c2 imul ecx, ecx, 0x43
004975c5 fstp dword ptr [esp + 4]
004975c9 mov dword ptr [esp + 0x24], ecx
004975cd fild dword ptr [esp + 0x24]
004975d1 fadd dword ptr [esi + 0xec]
004975d7 fstp dword ptr [esp + 0x24]
004975db fld dword ptr [esp + 0x24]
004975df fstp dword ptr [esp]
004975e2 push 0x3e
004975e4 mov ecx, esi
004975e6 call 0x438ce0
004975eb mov edx, dword ptr [esi]
004975ed mov eax, dword ptr [edx + 0x14]
004975f0 mov ecx, esi
004975f2 call eax
004975f4 pop edi
004975f5 pop esi
004975f6 pop ebp
004975f7 pop ebx
004975f8 mov esp, ebp
004975fa pop ebp
004975fb ret 
004975fc test ax, ax
004975ff jne 0x49774d
00497605 cmp word ptr [esi + 0x140], 8
0049760d jne 0x49774d
00497613 mov eax, dword ptr [esi + 0x170]
00497619 movsx ecx, byte ptr [esi + 0x104]
00497620 fld dword ptr [eax + 0xec]
00497626 fsub dword ptr [esi + 0xec]
0049762c mov dword ptr [esp + 0x14], ecx
00497630 sub esp, 8
00497633 fild dword ptr [esp + 0x1c]
00497637 fmulp st(1)
00497639 fstp dword ptr [esp + 0x1c]
0049763d fld dword ptr [esp + 0x1c]
00497641 fstp dword ptr [esp + 4]
00497645 fld dword ptr [eax + 0xf0]
0049764b fsub dword ptr [esi + 0xf0]
00497651 fstp dword ptr [esp + 0x1c]
00497655 fld dword ptr [esp + 0x1c]
00497659 fstp dword ptr [esp]
0049765c call 0x409760
00497661 add esp, 8
00497664 call 0x820230
00497669 neg ax
0049766c cmp ax, di
0049766f mov word ptr [esi + 0x7d4], ax
00497676 jge 0x49767f
00497678 mov word ptr [esi + 0x7d4], di
0049767f mov ebx, 0xa
00497684 cmp word ptr [esi + 0x7d4], bx
0049768b jle 0x497694
0049768d mov word ptr [esi + 0x7d4], bx
00497694 push 2
00497696 mov ecx, esi
00497698 call 0x464980
0049769d push 0x3c
0049769f push 0xc8
004976a4 mov ecx, esi
004976a6 call 0x47a9e0
004976ab mov dword ptr [esi + 0x190], ebp
004976b1 movsx edx, word ptr [esi + 0x7d4]
004976b8 mov dword ptr [esp + 0x14], edx
004976bc push 0x32
004976be mov ecx, esi
004976c0 fild dword ptr [esp + 0x18]
004976c4 fstp dword ptr [esp + 0x64c]
004976cb fld dword ptr [0x86782c]
004976d1 fstp dword ptr [esp + 0x650]
004976d8 fld1 
004976da fstp dword ptr [esp + 0x654]
004976e1 fldz 
004976e3 fstp dword ptr [esp + 0x658]
004976ea call 0x487870
004976ef fld dword ptr [esi + 0xf0]
004976f5 movzx eax, byte ptr [esi + 0x104]
004976fc fadd qword ptr [0x857b20]
00497702 push 4
00497704 lea ecx, [esp + 0x64c]
0049770b push ecx
0049770c push ebp
0049770d fstp dword ptr [esp + 0x20]
00497711 fld dword ptr [esp + 0x20]
00497715 push eax
00497716 movsx eax, al
00497719 lea edx, [eax + eax*2]
0049771c sub esp, 8
0049771f shl edx, 4
00497722 mov dword ptr [esp + 0x2c], edx
00497726 fstp dword ptr [esp + 4]
0049772a mov ecx, esi
0049772c fild dword ptr [esp + 0x2c]
00497730 fadd dword ptr [esi + 0xec]
00497736 fstp dword ptr [esp + 0x2c]
0049773a fld dword ptr [esp + 0x2c]
0049773e fstp dword ptr [esp]
00497741 push 0x321
00497746 call 0x46eb30
0049774b jmp 0x497752
0049774d mov ebx, 0xa
00497752 movzx eax, word ptr [esi + 0x13e]
00497759 cmp ax, bp
0049775c jne 0x49776b
0049775e cmp dword ptr [esi + 0x144], 0x19
00497765 jge 0x49d671
0049776b cmp ax, 2
0049776f jne 0x4a3dcc
00497775 cmp word ptr [esi + 0x142], 0
0049777d jne 0x4a3dcc
00497783 cmp word ptr [esi + 0x140], ax
0049778a jne 0x4a3dcc
00497790 mov eax, dword ptr [esi + 0x170]
00497796 movsx ecx, byte ptr [esi + 0x104]
0049779d fld dword ptr [eax + 0xec]
004977a3 fsub dword ptr [esi + 0xec]
004977a9 mov dword ptr [esp + 0x14], ecx
004977ad sub esp, 8
004977b0 fild dword ptr [esp + 0x1c]
004977b4 fmulp st(1)
004977b6 fstp dword ptr [esp + 0x1c]
004977ba fld dword ptr [esp + 0x1c]
004977be fstp dword ptr [esp + 4]
004977c2 fld dword ptr [eax + 0xf0]
004977c8 fsub dword ptr [esi + 0xf0]
004977ce fstp dword ptr [esp + 0x1c]
004977d2 fld dword ptr [esp + 0x1c]
004977d6 fstp dword ptr [esp]
004977d9 call 0x409760
004977de add esp, 8
004977e1 call 0x820230
004977e6 neg ax
004977e9 cmp ax, di
004977ec mov word ptr [esi + 0x7d4], ax
004977f3 jge 0x4977fc
004977f5 mov word ptr [esi + 0x7d4], di
004977fc cmp word ptr [esi + 0x7d4], bx
00497803 jle 0x49780c
00497805 mov word ptr [esi + 0x7d4], bx
0049780c push 2
0049780e mov ecx, esi
00497810 call 0x464980
00497815 push 0x3c
00497817 push 0xc8
0049781c mov ecx, esi
0049781e call 0x47a9e0
00497823 mov dword ptr [esi + 0x190], ebp
00497829 movsx edx, word ptr [esi + 0x7d4]
00497830 mov dword ptr [esp + 0x14], edx
00497834 push 0x32
00497836 mov ecx, esi
00497838 fild dword ptr [esp + 0x18]
0049783c fstp dword ptr [esp + 0x66c]
00497843 fld dword ptr [0x86782c]
00497849 fstp dword ptr [esp + 0x670]
00497850 fld1 
00497852 fst dword ptr [esp + 0x674]
00497859 fstp dword ptr [esp + 0x678]
00497860 call 0x487870
00497865 fld dword ptr [esi + 0xf0]
0049786b movzx eax, byte ptr [esi + 0x104]
00497872 fadd qword ptr [0x857b20]
00497878 push 4
0049787a lea ecx, [esp + 0x66c]
00497881 push ecx
00497882 push ebp
00497883 fstp dword ptr [esp + 0x20]
00497887 fld dword ptr [esp + 0x20]
0049788b push eax
0049788c movsx eax, al
0049788f lea edx, [eax + eax*2]
00497892 sub esp, 8
00497895 shl edx, 4
00497898 mov dword ptr [esp + 0x2c], edx
0049789c fstp dword ptr [esp + 4]
004978a0 mov ecx, esi
004978a2 fild dword ptr [esp + 0x2c]
004978a6 fadd dword ptr [esi + 0xec]
004978ac fstp dword ptr [esp + 0x2c]
004978b0 fld dword ptr [esp + 0x2c]
004978b4 fstp dword ptr [esp]
004978b7 push 0x321
004978bc call 0x46eb30
004978c1 pop edi
004978c2 pop esi
004978c3 pop ebp
004978c4 pop ebx
004978c5 mov esp, ebp
004978c7 pop ebp
004978c8 ret 
GAME 414 RANGE 00497a2d 00497e76
00497a2d cmp word ptr [esi + 0x13e], 3
00497a35 fstp st(0)
00497a37 jne 0x497a40
00497a39 mov ecx, esi
00497a3b call 0x487ca0
00497a40 movzx eax, word ptr [esi + 0x13e]
00497a47 test ax, ax
00497a4a jne 0x497a56
00497a4c cmp word ptr [esi + 0x140], 8
00497a54 jge 0x497a66
00497a56 cmp ax, 2
00497a5a jne 0x497a9b
00497a5c cmp word ptr [esi + 0x140], 4
00497a64 jl 0x497a9b
00497a66 fld dword ptr [0x85bc6c]
00497a6c mov ecx, esi
00497a6e fstp dword ptr [esi + 0x100]
00497a74 fld dword ptr [esi + 0xf8]
00497a7a fsub qword ptr [0x85b848]
00497a80 fstp dword ptr [esi + 0xf8]
00497a86 call 0x487ea0
00497a8b test al, al
00497a8d je 0x497a9b
00497a8f mov ecx, esi
00497a91 call 0x4636b0
00497a96 jmp 0x49295d
00497a9b cmp dword ptr [esi + 0x764], 0
00497aa2 jne 0x497aab
00497aa4 mov byte ptr [esi + 0x7f4], 0
00497aab mov ecx, esi
00497aad call 0x438c60
00497ab2 test al, al
00497ab4 je 0x497ac1
00497ab6 mov edx, dword ptr [esi]
00497ab8 mov eax, dword ptr [edx + 8]
00497abb push 0
00497abd mov ecx, esi
00497abf call eax
00497ac1 mov eax, dword ptr [esi + 0x144]
00497ac7 test eax, eax
00497ac9 jne 0x497afe
00497acb cmp word ptr [esi + 0x142], ax
00497ad2 jne 0x497afe
00497ad4 cmp word ptr [esi + 0x140], ax
00497adb jne 0x497afe
00497add mov ebp, 1
00497ae2 cmp word ptr [esi + 0x13e], bp
00497ae9 jne 0x497b03
00497aeb mov edx, dword ptr [esi]
00497aed mov eax, dword ptr [edx + 8]
00497af0 push 9
00497af2 mov ecx, esi
00497af4 call eax
00497af6 pop edi
00497af7 pop esi
00497af8 pop ebp
00497af9 pop ebx
00497afa mov esp, ebp
00497afc pop ebp
00497afd ret 
00497afe mov ebp, 1
00497b03 test eax, eax
00497b05 jne 0x497b23
00497b07 cmp word ptr [esi + 0x142], ax
00497b0e jne 0x497b23
00497b10 cmp word ptr [esi + 0x140], ax
00497b17 jne 0x497b23
00497b19 cmp word ptr [esi + 0x13e], 3
00497b21 je 0x497aeb
00497b23 cmp word ptr [esi + 0x13e], 0
00497b2b mov edi, 0xfffffff6
00497b30 jne 0x497cf7
00497b36 movzx eax, word ptr [esi + 0x142]
00497b3d test ax, ax
00497b40 jne 0x497cf7
00497b46 cmp word ptr [esi + 0x140], 4
00497b4e jne 0x497ba3
00497b50 cmp byte ptr [esi + 0x7f4], al
00497b56 je 0x497ba3
00497b58 movzx eax, byte ptr [esi + 0x104]
00497b5f fld dword ptr [esi + 0xf0]
00497b65 fadd qword ptr [0x858ed8]
00497b6b push ebp
00497b6c push eax
00497b6d movsx eax, al
00497b70 fstp dword ptr [esp + 0x1c]
00497b74 fld dword ptr [esp + 0x1c]
00497b78 mov ecx, eax
00497b7a shl ecx, 4
00497b7d sub esp, 8
00497b80 add ecx, eax
00497b82 add ecx, ecx
00497b84 fstp dword ptr [esp + 4]
00497b88 mov dword ptr [esp + 0x24], ecx
00497b8c fld dword ptr [esi + 0xec]
00497b92 fisub dword ptr [esp + 0x24]
00497b96 fstp dword ptr [esp + 0x24]
00497b9a fld dword ptr [esp + 0x24]
00497b9e jmp 0x4975df
00497ba3 test ax, ax
00497ba6 jne 0x497cf7
00497bac cmp word ptr [esi + 0x140], 5
00497bb4 jne 0x497cf7
00497bba push 0x32
00497bbc mov ecx, esi
00497bbe call 0x487870
00497bc3 mov eax, dword ptr [esi + 0x170]
00497bc9 movsx ecx, byte ptr [esi + 0x104]
00497bd0 fld dword ptr [eax + 0xec]
00497bd6 fsub dword ptr [esi + 0xec]
00497bdc mov dword ptr [esp + 0x14], ecx
00497be0 sub esp, 8
00497be3 fild dword ptr [esp + 0x1c]
00497be7 fmulp st(1)
00497be9 fstp dword ptr [esp + 0x1c]
00497bed fld dword ptr [esp + 0x1c]
00497bf1 fstp dword ptr [esp + 4]
00497bf5 fld dword ptr [eax + 0xf0]
00497bfb fsub dword ptr [esi + 0xf0]
00497c01 fstp dword ptr [esp + 0x1c]
00497c05 fld dword ptr [esp + 0x1c]
00497c09 fstp dword ptr [esp]
00497c0c call 0x409760
00497c11 add esp, 8
00497c14 call 0x820230
00497c19 neg ax
00497c1c cmp ax, di
00497c1f mov word ptr [esi + 0x7d4], ax
00497c26 jge 0x497c2f
00497c28 mov word ptr [esi + 0x7d4], di
00497c2f mov ebx, 0xa
00497c34 cmp word ptr [esi + 0x7d4], bx
00497c3b jle 0x497c44
00497c3d mov word ptr [esi + 0x7d4], bx
00497c44 push 2
00497c46 mov ecx, esi
00497c48 call 0x464980
00497c4d push 0x3c
00497c4f push 0xc8
00497c54 mov ecx, esi
00497c56 call 0x47a9e0
00497c5b mov dword ptr [esi + 0x190], ebp
00497c61 movsx edx, word ptr [esi + 0x7d4]
00497c68 mov dword ptr [esp + 0x14], edx
00497c6c push 4
00497c6e lea ecx, [esp + 0x6ac]
00497c75 fild dword ptr [esp + 0x18]
00497c79 push ecx
00497c7a push ebp
00497c7b mov ecx, esi
00497c7d fstp dword ptr [esp + 0x6b4]
00497c84 fld dword ptr [0x86782c]
00497c8a fstp dword ptr [esp + 0x6b8]
00497c91 fld1 
00497c93 fstp dword ptr [esp + 0x6bc]
00497c9a fldz 
00497c9c fstp dword ptr [esp + 0x6c0]
00497ca3 fld dword ptr [esi + 0xf0]
00497ca9 movzx eax, byte ptr [esi + 0x104]
00497cb0 fadd qword ptr [0x85bbc8]
00497cb6 push eax
00497cb7 movsx eax, al
00497cba fstp dword ptr [esp + 0x24]
00497cbe mov edx, eax
00497cc0 fld dword ptr [esp + 0x24]
00497cc4 shl edx, 5
00497cc7 sub edx, eax
00497cc9 sub esp, 8
00497ccc add edx, edx
00497cce mov dword ptr [esp + 0x2c], edx
00497cd2 fstp dword ptr [esp + 4]
00497cd6 fild dword ptr [esp + 0x2c]
00497cda fadd dword ptr [esi + 0xec]
00497ce0 fstp dword ptr [esp + 0x2c]
00497ce4 fld dword ptr [esp + 0x2c]
00497ce8 fstp dword ptr [esp]
00497ceb push 0x321
00497cf0 call 0x46eb30
00497cf5 jmp 0x497cfc
00497cf7 mov ebx, 0xa
00497cfc movzx eax, word ptr [esi + 0x13e]
00497d03 cmp ax, bp
00497d06 jne 0x497d15
00497d08 cmp dword ptr [esi + 0x144], 0x19
00497d0f jge 0x49d671
00497d15 cmp ax, 2
00497d19 jne 0x4a3dcc
00497d1f cmp word ptr [esi + 0x142], 0
00497d27 jne 0x4a3dcc
00497d2d cmp word ptr [esi + 0x140], bp
00497d34 jne 0x4a3dcc
00497d3a push 0x32
00497d3c mov ecx, esi
00497d3e call 0x487870
00497d43 mov eax, dword ptr [esi + 0x170]
00497d49 movsx ecx, byte ptr [esi + 0x104]
00497d50 fld dword ptr [eax + 0xec]
00497d56 fsub dword ptr [esi + 0xec]
00497d5c mov dword ptr [esp + 0x14], ecx
00497d60 sub esp, 8
00497d63 fild dword ptr [esp + 0x1c]
00497d67 fmulp st(1)
00497d69 fstp dword ptr [esp + 0x1c]
00497d6d fld dword ptr [esp + 0x1c]
00497d71 fstp dword ptr [esp + 4]
00497d75 fld dword ptr [eax + 0xf0]
00497d7b fsub dword ptr [esi + 0xf0]
00497d81 fstp dword ptr [esp + 0x1c]
00497d85 fld dword ptr [esp + 0x1c]
00497d89 fstp dword ptr [esp]
00497d8c call 0x409760
00497d91 add esp, 8
00497d94 call 0x820230
00497d99 neg ax
00497d9c cmp ax, di
00497d9f mov word ptr [esi + 0x7d4], ax
00497da6 jge 0x497daf
00497da8 mov word ptr [esi + 0x7d4], di
00497daf cmp word ptr [esi + 0x7d4], bx
00497db6 jle 0x497dbf
00497db8 mov word ptr [esi + 0x7d4], bx
00497dbf push 2
00497dc1 mov ecx, esi
00497dc3 call 0x464980
00497dc8 push 0x3c
00497dca push 0xc8
00497dcf mov ecx, esi
00497dd1 call 0x47a9e0
00497dd6 mov dword ptr [esi + 0x190], ebp
00497ddc movsx edx, word ptr [esi + 0x7d4]
00497de3 mov dword ptr [esp + 0x14], edx
00497de7 push 4
00497de9 lea ecx, [esp + 0x68c]
00497df0 fild dword ptr [esp + 0x18]
00497df4 push ecx
00497df5 push ebp
00497df6 mov ecx, esi
00497df8 fstp dword ptr [esp + 0x694]
00497dff fld dword ptr [0x86782c]
00497e05 fstp dword ptr [esp + 0x698]
00497e0c fld1 
00497e0e fst dword ptr [esp + 0x69c]
00497e15 fstp dword ptr [esp + 0x6a0]
00497e1c movzx eax, byte ptr [esi + 0x104]
00497e23 fld dword ptr [esi + 0xf0]
00497e29 fadd qword ptr [0x85bbc8]
00497e2f push eax
00497e30 movsx eax, al
00497e33 fstp dword ptr [esp + 0x24]
00497e37 mov edx, eax
00497e39 fld dword ptr [esp + 0x24]
00497e3d shl edx, 5
00497e40 sub edx, eax
00497e42 sub esp, 8
00497e45 add edx, edx
00497e47 mov dword ptr [esp + 0x2c], edx
00497e4b fstp dword ptr [esp + 4]
00497e4f fild dword ptr [esp + 0x2c]
00497e53 fadd dword ptr [esi + 0xec]
00497e59 fstp dword ptr [esp + 0x2c]
00497e5d fld dword ptr [esp + 0x2c]
00497e61 fstp dword ptr [esp]
00497e64 push 0x321
00497e69 call 0x46eb30
00497e6e pop edi
00497e6f pop esi
00497e70 pop ebp
00497e71 pop ebx
00497e72 mov esp, ebp
00497e74 pop ebp
00497e75 ret 
GAME 416 RANGE 00497e76 00498215
00497e76 cmp word ptr [esi + 0x13e], 3
00497e7e fstp st(0)
00497e80 jne 0x497e89
00497e82 mov ecx, esi
00497e84 call 0x487ca0
00497e89 movzx eax, word ptr [esi + 0x13e]
00497e90 test ax, ax
00497e93 jne 0x497e9f
00497e95 cmp word ptr [esi + 0x140], 4
00497e9d jge 0x497eaf
00497e9f cmp ax, 2
00497ea3 jne 0x497eff
00497ea5 cmp word ptr [esi + 0x140], 1
00497ead jl 0x497eff
00497eaf fld dword ptr [0x85bc6c]
00497eb5 mov ecx, esi
00497eb7 fstp dword ptr [esi + 0x100]
00497ebd fld dword ptr [esi + 0xf8]
00497ec3 fsub qword ptr [0x85b848]
00497ec9 fstp dword ptr [esi + 0xf8]
00497ecf call 0x487ea0
00497ed4 test al, al
00497ed6 je 0x497eff
00497ed8 mov ecx, esi
00497eda call 0x4636b0
00497edf mov ecx, esi
00497ee1 call 0x4397f0
00497ee6 fstp dword ptr [esi + 0xf0]
00497eec mov eax, dword ptr [esi]
00497eee mov edx, dword ptr [eax + 0xc]
00497ef1 push 3
00497ef3 mov ecx, esi
00497ef5 call edx
00497ef7 pop edi
00497ef8 pop esi
00497ef9 pop ebp
00497efa pop ebx
00497efb mov esp, ebp
00497efd pop ebp
00497efe ret 
00497eff cmp dword ptr [esi + 0x764], 0
00497f06 jne 0x497f0f
00497f08 mov byte ptr [esi + 0x7f4], 0
00497f0f mov ecx, esi
00497f11 call 0x438c60
00497f16 test al, al
00497f18 je 0x497f25
00497f1a mov eax, dword ptr [esi]
00497f1c mov edx, dword ptr [eax + 8]
00497f1f push 0
00497f21 mov ecx, esi
00497f23 call edx
00497f25 mov eax, dword ptr [esi + 0x144]
00497f2b test eax, eax
00497f2d jne 0x497f62
00497f2f cmp word ptr [esi + 0x142], ax
00497f36 jne 0x497f62
00497f38 cmp word ptr [esi + 0x140], ax
00497f3f jne 0x497f62
00497f41 mov edi, 1
00497f46 cmp word ptr [esi + 0x13e], di
00497f4d jne 0x497f67
00497f4f mov eax, dword ptr [esi]
00497f51 mov edx, dword ptr [eax + 8]
00497f54 push 9
00497f56 mov ecx, esi
00497f58 call edx
00497f5a pop edi
00497f5b pop esi
00497f5c pop ebp
00497f5d pop ebx
00497f5e mov esp, ebp
00497f60 pop ebp
00497f61 ret 
00497f62 mov edi, 1
00497f67 test eax, eax
00497f69 jne 0x497f87
00497f6b cmp word ptr [esi + 0x142], ax
00497f72 jne 0x497f87
00497f74 cmp word ptr [esi + 0x140], ax
00497f7b jne 0x497f87
00497f7d cmp word ptr [esi + 0x13e], 3
00497f85 je 0x497f4f
00497f87 cmp word ptr [esi + 0x13e], 0
00497f8f jne 0x4980f6
00497f95 movzx eax, word ptr [esi + 0x142]
00497f9c test ax, ax
00497f9f jne 0x4980f6
00497fa5 cmp word ptr [esi + 0x140], 3
00497fad jne 0x498004
00497faf cmp byte ptr [esi + 0x7f4], al
00497fb5 je 0x498004
00497fb7 movzx eax, byte ptr [esi + 0x104]
00497fbe fld dword ptr [esi + 0xf0]
00497fc4 fadd qword ptr [0x85bbc0]
00497fca push edi
00497fcb push eax
00497fcc movsx eax, al
00497fcf fstp dword ptr [esp + 0x1c]
00497fd3 fld dword ptr [esp + 0x1c]
00497fd7 lea ecx, [eax*8]
00497fde sub esp, 8
00497fe1 sub ecx, eax
00497fe3 add ecx, ecx
00497fe5 fstp dword ptr [esp + 4]
00497fe9 mov dword ptr [esp + 0x24], ecx
00497fed fild dword ptr [esp + 0x24]
00497ff1 fadd dword ptr [esi + 0xec]
00497ff7 fstp dword ptr [esp + 0x24]
00497ffb fld dword ptr [esp + 0x24]
00497fff jmp 0x4975df
00498004 test ax, ax
00498007 jne 0x4980f6
0049800d cmp word ptr [esi + 0x140], 4
00498015 jne 0x4980f6
0049801b fld dword ptr [0x85b858]
00498021 push 2
00498023 fstp dword ptr [esi + 0xf4]
00498029 mov ecx, esi
0049802b fld dword ptr [0x85bbbc]
00498031 fstp dword ptr [esi + 0xf8]
00498037 fld dword ptr [0x85bc6c]
0049803d fstp dword ptr [esi + 0x100]
00498043 fld dword ptr [0x85b98c]
00498049 fstp dword ptr [esi + 0x7e4]
0049804f call 0x464980
00498054 push 0x3c
00498056 push 0xc8
0049805b mov ecx, esi
0049805d call 0x47a9e0
00498062 push 0x32
00498064 mov ecx, esi
00498066 mov dword ptr [esi + 0x190], edi
0049806c call 0x487870
00498071 fld dword ptr [esi + 0x7e4]
00498077 fstp dword ptr [esp + 0x6c8]
0049807e push 4
00498080 fld dword ptr [0x86782c]
00498086 lea ecx, [esp + 0x6cc]
0049808d fstp dword ptr [esp + 0x6d0]
00498094 push ecx
00498095 fld1 
00498097 push edi
00498098 fstp dword ptr [esp + 0x6dc]
0049809f mov ecx, esi
004980a1 fldz 
004980a3 fstp dword ptr [esp + 0x6e0]
004980aa fld dword ptr [esi + 0xf0]
004980b0 movzx eax, byte ptr [esi + 0x104]
004980b7 fadd qword ptr [0x857938]
004980bd movsx edx, al
004980c0 imul edx, edx, 0x37
004980c3 fstp dword ptr [esp + 0x20]
004980c7 fld dword ptr [esp + 0x20]
004980cb push eax
004980cc sub esp, 8
004980cf mov dword ptr [esp + 0x2c], edx
004980d3 fstp dword ptr [esp + 4]
004980d7 fild dword ptr [esp + 0x2c]
004980db fadd dword ptr [esi + 0xec]
004980e1 fstp dword ptr [esp + 0x2c]
004980e5 fld dword ptr [esp + 0x2c]
004980e9 fstp dword ptr [esp]
004980ec push 0x321
004980f1 call 0x46eb30
004980f6 movzx eax, word ptr [esi + 0x13e]
004980fd cmp ax, di
00498100 jne 0x49810f
00498102 cmp dword ptr [esi + 0x144], 0x19
00498109 jge 0x49d671
0049810f cmp ax, 2
00498113 jne 0x4a3dcc
00498119 cmp word ptr [esi + 0x142], 0
00498121 jne 0x4a3dcc
00498127 cmp word ptr [esi + 0x140], di
0049812e jne 0x4a3dcc
00498134 fld dword ptr [0x85b858]
0049813a push 2
0049813c fstp dword ptr [esi + 0xf4]
00498142 mov ecx, esi
00498144 fld dword ptr [0x85bbbc]
0049814a fstp dword ptr [esi + 0xf8]
00498150 fld dword ptr [0x85bc6c]
00498156 fstp dword ptr [esi + 0x100]
0049815c fld dword ptr [0x85b98c]
00498162 fstp dword ptr [esi + 0x7e4]
00498168 call 0x464980
0049816d push 0x3c
0049816f push 0xc8
00498174 mov ecx, esi
00498176 call 0x47a9e0
0049817b push 0x32
0049817d mov ecx, esi
0049817f mov dword ptr [esi + 0x190], edi
00498185 call 0x487870
0049818a fld dword ptr [esi + 0x7e4]
00498190 fstp dword ptr [esp + 0x658]
00498197 push 4
00498199 fld dword ptr [0x86782c]
0049819f lea ecx, [esp + 0x65c]
004981a6 fstp dword ptr [esp + 0x660]
004981ad push ecx
004981ae fld1 
004981b0 push edi
004981b1 fst dword ptr [esp + 0x66c]
004981b8 mov ecx, esi
004981ba fstp dword ptr [esp + 0x670]
004981c1 movzx eax, byte ptr [esi + 0x104]
004981c8 fld dword ptr [esi + 0xf0]
004981ce fadd qword ptr [0x857938]
004981d4 movsx edx, al
004981d7 imul edx, edx, 0x37
004981da fstp dword ptr [esp + 0x20]
004981de fld dword ptr [esp + 0x20]
004981e2 push eax
004981e3 sub esp, 8
004981e6 mov dword ptr [esp + 0x2c], edx
004981ea fstp dword ptr [esp + 4]
004981ee fild dword ptr [esp + 0x2c]
004981f2 fadd dword ptr [esi + 0xec]
004981f8 fstp dword ptr [esp + 0x2c]
004981fc fld dword ptr [esp + 0x2c]
00498200 fstp dword ptr [esp]
00498203 push 0x321
00498208 call 0x46eb30
0049820d pop edi
0049820e pop esi
0049820f pop ebp
00498210 pop ebx
00498211 mov esp, ebp
00498213 pop ebp
00498214 ret 