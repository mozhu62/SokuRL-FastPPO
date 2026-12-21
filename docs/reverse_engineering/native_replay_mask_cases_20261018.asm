; EXE SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e
; GameAction 502, entry 00498D8C
00498D8C cmp word ptr [esi + 0x13e], 5
00498D94 fstp st(0)
00498D96 jne 0x498da4
00498D98 mov ecx, esi
00498D9A call 0x487ca0
00498D9F mov edx, 1
00498DA4 mov byte ptr [esi + 0x18c], 0
00498DAB cmp word ptr [esi + 0x13e], dx
00498DB2 jg 0x498dc4
00498DB4 cmp dword ptr [esi + 0x760], 0
00498DBB jne 0x498dc4
00498DBD mov byte ptr [esi + 0x7f4], 0
00498DC4 movzx eax, word ptr [esi + 0x13e]
00498DCB cmp ax, 5
00498DCF jge 0x498e27
00498DD1 cmp ax, 4
00498DD5 jne 0x498df5
00498DD7 fld dword ptr [0x85bc6c]
00498DDD fstp dword ptr [esi + 0x100]
00498DE3 fld dword ptr [esi + 0xf8]
00498DE9 fsub qword ptr [0x85b848]
00498DEF fstp dword ptr [esi + 0xf8]
00498DF5 mov ecx, esi
00498DF7 call 0x487ea0
00498DFC test al, al
00498DFE je 0x498e27
00498E00 mov ecx, esi
00498E02 call 0x4636b0
00498E07 mov ecx, esi
00498E09 call 0x4397f0
00498E0E fstp dword ptr [esi + 0xf0]
00498E14 mov edx, dword ptr [esi]
00498E16 mov eax, dword ptr [edx + 0xc]
00498E19 push 5
00498E1B mov ecx, esi
00498E1D call eax
00498E1F pop edi
00498E20 pop esi
00498E21 pop ebp
00498E22 pop ebx
00498E23 mov esp, ebp
00498E25 pop ebp
00498E26 ret 
00498E27 cmp word ptr [esi + 0x13e], 2
00498E2F jne 0x4991fb
00498E35 cmp word ptr [esi + 0x142], 0
00498E3D jne 0x4991fb
00498E43 cmp word ptr [esi + 0x140], 1
00498E4B jne 0x4991fb
00498E51 push 0x78
00498E53 push 0xc8
00498E58 mov ecx, esi
00498E5A call 0x47a9e0
00498E5F mov edi, 1
00498E64 push 0x32
00498E66 mov ecx, esi
00498E68 mov dword ptr [esi + 0x190], edi
00498E6E call 0x487870
00498E73 push 4
00498E75 mov ecx, esi
00498E77 call 0x464980
00498E7C cmp word ptr [esi + 0x7d6], 0
00498E84 jne 0x498f82
00498E8A fld dword ptr [0x85ae94]
00498E90 push 3
00498E92 fstp dword ptr [esp + 0x22c]
00498E99 lea ecx, [esp + 0x22c]
00498EA0 fld dword ptr [0x85b3b0]
00498EA6 push ecx
00498EA7 fstp dword ptr [esp + 0x234]
00498EAE push edi
00498EAF fldz 
00498EB1 mov ecx, esi
00498EB3 fstp dword ptr [esp + 0x23c]
00498EBA movzx eax, byte ptr [esi + 0x104]
00498EC1 fld dword ptr [esi + 0xf0]
00498EC7 fadd qword ptr [0x85bbc8]
00498ECD movsx edx, al
00498ED0 imul edx, edx, 0x32
00498ED3 fstp dword ptr [esp + 0x20]
00498ED7 fld dword ptr [esp + 0x20]
00498EDB push eax
00498EDC sub esp, 8
00498EDF mov dword ptr [esp + 0x2c], edx
00498EE3 fstp dword ptr [esp + 4]
00498EE7 fild dword ptr [esp + 0x2c]
00498EEB fadd dword ptr [esi + 0xec]
00498EF1 fstp dword ptr [esp + 0x2c]
00498EF5 fld dword ptr [esp + 0x2c]
00498EF9 fstp dword ptr [esp]
00498EFC push 0x32a
00498F01 call 0x46eb30
00498F06 fld dword ptr [0x85b9e0]
00498F0C fstp dword ptr [esp + 0x228]
00498F13 push 3
00498F15 fld dword ptr [0x85b3b0]
00498F1B lea ecx, [esp + 0x22c]
00498F22 fstp dword ptr [esp + 0x230]
00498F29 push ecx
00498F2A fldz 
00498F2C push edi
00498F2D fstp dword ptr [esp + 0x23c]
00498F34 mov ecx, esi
00498F36 movzx eax, byte ptr [esi + 0x104]
00498F3D fld dword ptr [esi + 0xf0]
00498F43 fadd qword ptr [0x85bbc8]
00498F49 movsx edx, al
00498F4C imul edx, edx, 0x32
00498F4F fstp dword ptr [esp + 0x20]
00498F53 fld dword ptr [esp + 0x20]
00498F57 push eax
00498F58 sub esp, 8
00498F5B mov dword ptr [esp + 0x2c], edx
00498F5F fstp dword ptr [esp + 4]
00498F63 fild dword ptr [esp + 0x2c]
00498F67 fadd dword ptr [esi + 0xec]
00498F6D fstp dword ptr [esp + 0x2c]
00498F71 fld dword ptr [esp + 0x2c]
00498F75 fstp dword ptr [esp]
00498F78 push 0x32a
00498F7D call 0x46eb30
00498F82 cmp word ptr [esi + 0x7d6], di
00498F89 jne 0x4990bb
00498F8F mov edi, 0x14
00498F94 mov dword ptr [esp + 0x2c], edi
00498F98 fild dword ptr [esp + 0x2c]
00498F9C push 3
00498F9E lea ecx, [esp + 0x454]
00498FA5 push ecx
00498FA6 fstp dword ptr [esp + 0x458]
00498FAD push 1
00498FAF fld dword ptr [0x85b3b0]
00498FB5 mov ecx, esi
00498FB7 fstp dword ptr [esp + 0x460]
00498FBE fldz 
00498FC0 fstp dword ptr [esp + 0x464]
00498FC7 movzx eax, byte ptr [esi + 0x104]
00498FCE fld dword ptr [esi + 0xf0]
00498FD4 fadd qword ptr [0x85bbc8]
00498FDA movsx edx, al
00498FDD imul edx, edx, 0x32
00498FE0 fstp dword ptr [esp + 0x20]
00498FE4 fld dword ptr [esp + 0x20]
00498FE8 push eax
00498FE9 sub esp, 8
00498FEC mov dword ptr [esp + 0x2c], edx
00498FF0 fstp dword ptr [esp + 4]
00498FF4 fild dword ptr [esp + 0x2c]
00498FF8 fadd dword ptr [esi + 0xec]
00498FFE fstp dword ptr [esp + 0x2c]
00499002 fld dword ptr [esp + 0x2c]
00499006 fstp dword ptr [esp]
00499009 push 0x32a
0049900E call 0x46eb30
00499013 add edi, 0x14
00499016 cmp edi, 0x3c
00499019 mov dword ptr [esp + 0x2c], edi
0049901D jl 0x498f98
00499023 mov edi, 0xffffffec
00499028 mov dword ptr [esp + 0x2c], edi
0049902C lea esp, [esp]
00499030 fild dword ptr [esp + 0x2c]
00499034 push 3
00499036 lea ecx, [esp + 0x58c]
0049903D push ecx
0049903E fstp dword ptr [esp + 0x590]
00499045 push 1
00499047 fld dword ptr [0x85b3b0]
0049904D mov ecx, esi
0049904F fstp dword ptr [esp + 0x598]
00499056 fldz 
00499058 fstp dword ptr [esp + 0x59c]
0049905F movzx eax, byte ptr [esi + 0x104]
00499066 fld dword ptr [esi + 0xf0]
0049906C fadd qword ptr [0x85bbc8]
00499072 movsx edx, al
00499075 imul edx, edx, 0x32
00499078 fstp dword ptr [esp + 0x20]
0049907C fld dword ptr [esp + 0x20]
00499080 push eax
00499081 sub esp, 8
00499084 mov dword ptr [esp + 0x2c], edx
00499088 fstp dword ptr [esp + 4]
0049908C fild dword ptr [esp + 0x2c]
00499090 fadd dword ptr [esi + 0xec]
00499096 fstp dword ptr [esp + 0x2c]
0049909A fld dword ptr [esp + 0x2c]
0049909E fstp dword ptr [esp]
004990A1 push 0x32a
004990A6 call 0x46eb30
004990AB sub edi, 0x14
004990AE cmp edi, -0x3c
004990B1 mov dword ptr [esp + 0x2c], edi
004990B5 jg 0x499030
004990BB cmp word ptr [esi + 0x7d6], 2
004990C3 jne 0x4991fb
004990C9 mov edi, 0x14
004990CE mov dword ptr [esp + 0x2c], edi
004990D2 fild dword ptr [esp + 0x2c]
004990D6 push 3
004990D8 lea ecx, [esp + 0x46c]
004990DF push ecx
004990E0 fstp dword ptr [esp + 0x470]
004990E7 push 1
004990E9 fld dword ptr [0x85b3b0]
004990EF mov ecx, esi
004990F1 fstp dword ptr [esp + 0x478]
004990F8 fldz 
004990FA fstp dword ptr [esp + 0x47c]
00499101 movzx eax, byte ptr [esi + 0x104]
00499108 fld dword ptr [esi + 0xf0]
; GameAction 503, entry 004992EA
004992EA cmp word ptr [esi + 0x13e], 5
004992F2 fstp st(0)
004992F4 jne 0x499302
004992F6 mov ecx, esi
004992F8 call 0x487ca0
004992FD mov edx, 1
00499302 mov byte ptr [esi + 0x18c], 0
00499309 cmp word ptr [esi + 0x13e], dx
00499310 jg 0x499322
00499312 cmp dword ptr [esi + 0x764], 0
00499319 jne 0x499322
0049931B mov byte ptr [esi + 0x7f4], 0
00499322 movzx eax, word ptr [esi + 0x13e]
00499329 cmp ax, 5
0049932D jge 0x499362
0049932F cmp ax, 4
00499333 jne 0x499353
00499335 fld dword ptr [0x85bc6c]
0049933B fstp dword ptr [esi + 0x100]
00499341 fld dword ptr [esi + 0xf8]
00499347 fsub qword ptr [0x85b848]
0049934D fstp dword ptr [esi + 0xf8]
00499353 mov ecx, esi
00499355 call 0x487ea0
0049935A test al, al
0049935C jne 0x498e00
00499362 cmp word ptr [esi + 0x13e], 2
0049936A jne 0x49973b
00499370 cmp word ptr [esi + 0x142], 0
00499378 jne 0x49973b
0049937E cmp word ptr [esi + 0x140], 1
00499386 jne 0x49973b
0049938C push 0x78
0049938E push 0xc8
00499393 mov ecx, esi
00499395 call 0x47a9e0
0049939A mov edi, 1
0049939F push 0x32
004993A1 mov ecx, esi
004993A3 mov dword ptr [esi + 0x190], edi
004993A9 call 0x487870
004993AE push 4
004993B0 mov ecx, esi
004993B2 call 0x464980
004993B7 cmp word ptr [esi + 0x7d6], 0
004993BF jne 0x4994bd
004993C5 fld dword ptr [0x85ae94]
004993CB push 3
004993CD fstp dword ptr [esp + 0x280]
004993D4 lea ecx, [esp + 0x280]
004993DB fld dword ptr [0x85b3b0]
004993E1 push ecx
004993E2 fstp dword ptr [esp + 0x288]
004993E9 push edi
004993EA fldz 
004993EC mov ecx, esi
004993EE fstp dword ptr [esp + 0x290]
004993F5 movzx eax, byte ptr [esi + 0x104]
004993FC fld dword ptr [esi + 0xf0]
00499402 fadd qword ptr [0x85bbc8]
00499408 movsx edx, al
0049940B imul edx, edx, 0x32
0049940E fstp dword ptr [esp + 0x20]
00499412 fld dword ptr [esp + 0x20]
00499416 push eax
00499417 sub esp, 8
0049941A mov dword ptr [esp + 0x2c], edx
0049941E fstp dword ptr [esp + 4]
00499422 fild dword ptr [esp + 0x2c]
00499426 fadd dword ptr [esi + 0xec]
0049942C fstp dword ptr [esp + 0x2c]
00499430 fld dword ptr [esp + 0x2c]
00499434 fstp dword ptr [esp]
00499437 push 0x32a
0049943C call 0x46eb30
00499441 fld dword ptr [0x85b9e0]
00499447 fstp dword ptr [esp + 0x27c]
0049944E push 3
00499450 fld dword ptr [0x85b3b0]
00499456 lea ecx, [esp + 0x280]
0049945D fstp dword ptr [esp + 0x284]
00499464 push ecx
00499465 fldz 
00499467 push edi
00499468 fstp dword ptr [esp + 0x290]
0049946F mov ecx, esi
00499471 movzx eax, byte ptr [esi + 0x104]
00499478 fld dword ptr [esi + 0xf0]
0049947E fadd qword ptr [0x85bbc8]
00499484 movsx edx, al
00499487 imul edx, edx, 0x32
0049948A fstp dword ptr [esp + 0x20]
0049948E fld dword ptr [esp + 0x20]
00499492 push eax
00499493 sub esp, 8
00499496 mov dword ptr [esp + 0x2c], edx
0049949A fstp dword ptr [esp + 4]
0049949E fild dword ptr [esp + 0x2c]
004994A2 fadd dword ptr [esi + 0xec]
004994A8 fstp dword ptr [esp + 0x2c]
004994AC fld dword ptr [esp + 0x2c]
004994B0 fstp dword ptr [esp]
004994B3 push 0x32a
004994B8 call 0x46eb30
004994BD cmp word ptr [esi + 0x7d6], di
004994C4 jne 0x4995fb
004994CA mov edi, 0x14
004994CF mov dword ptr [esp + 0x2c], edi
004994D3 fild dword ptr [esp + 0x2c]
004994D7 push 3
004994D9 lea ecx, [esp + 0x484]
004994E0 push ecx
004994E1 fstp dword ptr [esp + 0x488]
004994E8 push 1
004994EA fld dword ptr [0x85b3b0]
004994F0 mov ecx, esi
004994F2 fstp dword ptr [esp + 0x490]
004994F9 fldz 
004994FB fstp dword ptr [esp + 0x494]
00499502 movzx eax, byte ptr [esi + 0x104]
00499509 fld dword ptr [esi + 0xf0]
0049950F fadd qword ptr [0x85bbc8]
00499515 movsx edx, al
00499518 imul edx, edx, 0x32
0049951B fstp dword ptr [esp + 0x20]
0049951F fld dword ptr [esp + 0x20]
00499523 push eax
00499524 sub esp, 8
00499527 mov dword ptr [esp + 0x2c], edx
0049952B fstp dword ptr [esp + 4]
0049952F fild dword ptr [esp + 0x2c]
00499533 fadd dword ptr [esi + 0xec]
00499539 fstp dword ptr [esp + 0x2c]
0049953D fld dword ptr [esp + 0x2c]
00499541 fstp dword ptr [esp]
00499544 push 0x32a
00499549 call 0x46eb30
0049954E add edi, 0x14
00499551 cmp edi, 0x3c
00499554 mov dword ptr [esp + 0x2c], edi
00499558 jl 0x4994d3
0049955E mov edi, 0xffffffec
00499563 mov dword ptr [esp + 0x2c], edi
00499567 jmp 0x499570
00499569 lea esp, [esp]
00499570 fild dword ptr [esp + 0x2c]
00499574 push 3
00499576 lea ecx, [esp + 0x5a4]
0049957D push ecx
0049957E fstp dword ptr [esp + 0x5a8]
00499585 push 1
00499587 fld dword ptr [0x85b3b0]
0049958D mov ecx, esi
0049958F fstp dword ptr [esp + 0x5b0]
00499596 fldz 
00499598 fstp dword ptr [esp + 0x5b4]
0049959F movzx eax, byte ptr [esi + 0x104]
004995A6 fld dword ptr [esi + 0xf0]
004995AC fadd qword ptr [0x85bbc8]
004995B2 movsx edx, al
004995B5 imul edx, edx, 0x32
004995B8 fstp dword ptr [esp + 0x20]
004995BC fld dword ptr [esp + 0x20]
004995C0 push eax
004995C1 sub esp, 8
004995C4 mov dword ptr [esp + 0x2c], edx
004995C8 fstp dword ptr [esp + 4]
004995CC fild dword ptr [esp + 0x2c]
004995D0 fadd dword ptr [esi + 0xec]
004995D6 fstp dword ptr [esp + 0x2c]
004995DA fld dword ptr [esp + 0x2c]
004995DE fstp dword ptr [esp]
004995E1 push 0x32a
004995E6 call 0x46eb30
004995EB sub edi, 0x14
004995EE cmp edi, -0x3c
004995F1 mov dword ptr [esp + 0x2c], edi
004995F5 jg 0x499570
004995FB cmp word ptr [esi + 0x7d6], 2
00499603 jne 0x49973b
00499609 mov edi, 0x14
0049960E mov dword ptr [esp + 0x2c], edi
00499612 fild dword ptr [esp + 0x2c]
00499616 push 3
00499618 lea ecx, [esp + 0x49c]
0049961F push ecx
00499620 fstp dword ptr [esp + 0x4a0]
00499627 push 1
00499629 fld dword ptr [0x85b3b0]
0049962F mov ecx, esi
00499631 fstp dword ptr [esp + 0x4a8]
00499638 fldz 
0049963A fstp dword ptr [esp + 0x4ac]
00499641 movzx eax, byte ptr [esi + 0x104]
00499648 fld dword ptr [esi + 0xf0]
0049964E fadd qword ptr [0x85bbc8]
00499654 movsx edx, al
00499657 imul edx, edx, 0x32
0049965A fstp dword ptr [esp + 0x20]
0049965E fld dword ptr [esp + 0x20]
00499662 push eax
00499663 sub esp, 8
00499666 mov dword ptr [esp + 0x2c], edx
0049966A fstp dword ptr [esp + 4]
; GameAction 507, entry 0049A7A9
0049A7A9 mov edi, 5
0049A7AE fstp st(0)
0049A7B0 cmp word ptr [esi + 0x13e], di
0049A7B7 jne 0x49a7c5
0049A7B9 mov ecx, esi
0049A7BB call 0x487ca0
0049A7C0 mov edx, 1
0049A7C5 mov byte ptr [esi + 0x18c], 4
0049A7CC cmp word ptr [esi + 0x13e], dx
0049A7D3 jg 0x49a7e5
0049A7D5 cmp dword ptr [esi + 0x760], 0
0049A7DC jne 0x49a7e5
0049A7DE mov byte ptr [esi + 0x7f4], 0
0049A7E5 movzx eax, word ptr [esi + 0x13e]
0049A7EC cmp ax, di
0049A7EF jge 0x49a846
0049A7F1 cmp ax, 4
0049A7F5 jne 0x49a815
0049A7F7 fld dword ptr [0x85bc6c]
0049A7FD fstp dword ptr [esi + 0x100]
0049A803 fld dword ptr [esi + 0xf8]
0049A809 fsub qword ptr [0x85b848]
0049A80F fstp dword ptr [esi + 0xf8]
0049A815 mov ecx, esi
0049A817 call 0x487ea0
0049A81C test al, al
0049A81E je 0x49a846
0049A820 mov ecx, esi
0049A822 call 0x4636b0
0049A827 mov ecx, esi
0049A829 call 0x4397f0
0049A82E fstp dword ptr [esi + 0xf0]
0049A834 mov edx, dword ptr [esi]
0049A836 mov eax, dword ptr [edx + 0xc]
0049A839 push edi
0049A83A mov ecx, esi
0049A83C call eax
0049A83E pop edi
0049A83F pop esi
0049A840 pop ebp
0049A841 pop ebx
0049A842 mov esp, ebp
0049A844 pop ebp
0049A845 ret 
0049A846 mov ebp, 2
0049A84B cmp word ptr [esi + 0x13e], bp
0049A852 lea ebx, [ebp - 1]
0049A855 jne 0x49ae9e
0049A85B cmp word ptr [esi + 0x142], 0
0049A863 jne 0x49ae9e
0049A869 cmp word ptr [esi + 0x140], bx
0049A870 jne 0x49ae9e
0049A876 push 0x78
0049A878 push 0xc8
0049A87D mov ecx, esi
0049A87F call 0x47a9e0
0049A884 push 0x32
0049A886 mov ecx, esi
0049A888 mov dword ptr [esi + 0x190], ebx
0049A88E call 0x487870
0049A893 push ebp
0049A894 mov ecx, esi
0049A896 call 0x464980
0049A89B cmp word ptr [esi + 0x7d6], 0
0049A8A3 movsx ecx, byte ptr [esi + 0x6a8]
0049A8AA mov dword ptr [esp + 0x18], ecx
0049A8AE fild dword ptr [esp + 0x18]
0049A8B2 fsub qword ptr [0x8677c8]
0049A8B8 fstp dword ptr [esp + 0x30]
0049A8BC jne 0x49aa3e
0049A8C2 fld dword ptr [0x86782c]
0049A8C8 push 3
0049A8CA fstp dword ptr [esp + 0x158]
0049A8D1 lea edx, [esp + 0x158]
0049A8D8 fld dword ptr [esp + 0x34]
0049A8DC push edx
0049A8DD fadd qword ptr [0x85bbb0]
0049A8E3 push ebx
0049A8E4 mov ecx, esi
0049A8E6 fstp dword ptr [esp + 0x20]
0049A8EA fld dword ptr [esp + 0x20]
0049A8EE fstp dword ptr [esp + 0x164]
0049A8F5 fldz 
0049A8F7 fstp dword ptr [esp + 0x168]
0049A8FE movzx eax, byte ptr [esi + 0x104]
0049A905 fld dword ptr [esi + 0xf0]
0049A90B fadd qword ptr [0x85bbc8]
0049A911 push eax
0049A912 movsx eax, al
0049A915 imul eax, eax, 0x32
0049A918 fstp dword ptr [esp + 0x28]
0049A91C fld dword ptr [esp + 0x28]
0049A920 sub esp, 8
0049A923 mov dword ptr [esp + 0x30], eax
0049A927 fstp dword ptr [esp + 4]
0049A92B fild dword ptr [esp + 0x30]
0049A92F fadd dword ptr [esi + 0xec]
0049A935 fstp dword ptr [esp + 0x30]
0049A939 fld dword ptr [esp + 0x30]
0049A93D fstp dword ptr [esp]
0049A940 push 0x32b
0049A945 call 0x46eb30
0049A94A fldz 
0049A94C fst dword ptr [esp + 0x154]
0049A953 push 3
0049A955 fld dword ptr [esp + 0x34]
0049A959 lea ecx, [esp + 0x158]
0049A960 fadd qword ptr [0x859b00]
0049A966 push ecx
0049A967 push ebx
0049A968 mov ecx, esi
0049A96A fstp dword ptr [esp + 0x164]
0049A971 fstp dword ptr [esp + 0x168]
0049A978 movzx eax, byte ptr [esi + 0x104]
0049A97F fld dword ptr [esi + 0xf0]
0049A985 movsx edx, al
0049A988 fadd qword ptr [0x85bbc8]
0049A98E imul edx, edx, 0x32
0049A991 fstp dword ptr [esp + 0x24]
0049A995 fld dword ptr [esp + 0x24]
0049A999 push eax
0049A99A sub esp, 8
0049A99D mov dword ptr [esp + 0x30], edx
0049A9A1 fstp dword ptr [esp + 4]
0049A9A5 fild dword ptr [esp + 0x30]
0049A9A9 fadd dword ptr [esi + 0xec]
0049A9AF fstp dword ptr [esp + 0x30]
0049A9B3 fld dword ptr [esp + 0x30]
0049A9B7 fstp dword ptr [esp]
0049A9BA push 0x32b
0049A9BF call 0x46eb30
0049A9C4 fld dword ptr [0x85b908]
0049A9CA fstp dword ptr [esp + 0x154]
0049A9D1 push 3
0049A9D3 fld dword ptr [esp + 0x18]
0049A9D7 lea ecx, [esp + 0x158]
0049A9DE fstp dword ptr [esp + 0x15c]
0049A9E5 push ecx
0049A9E6 fldz 
0049A9E8 push ebx
0049A9E9 fstp dword ptr [esp + 0x168]
0049A9F0 fld dword ptr [esi + 0xf0]
0049A9F6 movzx eax, byte ptr [esi + 0x104]
0049A9FD fadd qword ptr [0x85bbc8]
0049AA03 push eax
0049AA04 movsx edx, al
0049AA07 fstp dword ptr [esp + 0x28]
0049AA0B sub esp, 8
0049AA0E imul edx, edx, 0x32
0049AA11 fld dword ptr [esp + 0x30]
0049AA15 fstp dword ptr [esp + 4]
0049AA19 mov dword ptr [esp + 0x30], edx
0049AA1D fild dword ptr [esp + 0x30]
0049AA21 mov ecx, esi
0049AA23 fadd dword ptr [esi + 0xec]
0049AA29 fstp dword ptr [esp + 0x30]
0049AA2D fld dword ptr [esp + 0x30]
0049AA31 fstp dword ptr [esp]
0049AA34 push 0x32b
0049AA39 call 0x46eb30
0049AA3E cmp word ptr [esi + 0x7d6], bx
0049AA45 jne 0x49ac4f
0049AA4B fld dword ptr [0x85b3b0]
0049AA51 push 3
0049AA53 fstp dword ptr [esp + 0xf8]
0049AA5A lea ecx, [esp + 0xf8]
0049AA61 fld dword ptr [esp + 0x34]
0049AA65 push ecx
0049AA66 fadd qword ptr [0x859b00]
0049AA6C push ebx
0049AA6D mov ecx, esi
0049AA6F fstp dword ptr [esp + 0x20]
0049AA73 fld dword ptr [esp + 0x20]
0049AA77 fstp dword ptr [esp + 0x104]
0049AA7E fldz 
0049AA80 fstp dword ptr [esp + 0x108]
0049AA87 movzx eax, byte ptr [esi + 0x104]
0049AA8E fld dword ptr [esi + 0xf0]
0049AA94 fadd qword ptr [0x85bbc8]
0049AA9A movsx edx, al
0049AA9D imul edx, edx, 0x32
0049AAA0 fstp dword ptr [esp + 0x24]
0049AAA4 fld dword ptr [esp + 0x24]
0049AAA8 push eax
0049AAA9 sub esp, 8
0049AAAC mov dword ptr [esp + 0x30], edx
0049AAB0 fstp dword ptr [esp + 4]
0049AAB4 fild dword ptr [esp + 0x30]
0049AAB8 fadd dword ptr [esi + 0xec]
0049AABE fstp dword ptr [esp + 0x30]
0049AAC2 fld dword ptr [esp + 0x30]
0049AAC6 fstp dword ptr [esp]
0049AAC9 push 0x32b
0049AACE call 0x46eb30
0049AAD3 fld dword ptr [0x85b870]
0049AAD9 fstp dword ptr [esp + 0xf4]
0049AAE0 push 3
0049AAE2 fld dword ptr [esp + 0x34]
0049AAE6 lea ecx, [esp + 0xf8]
0049AAED fadd qword ptr [0x85bba8]
0049AAF3 push ecx
0049AAF4 push ebx
0049AAF5 mov ecx, esi
0049AAF7 fstp dword ptr [esp + 0x38]
0049AAFB fld dword ptr [esp + 0x38]
0049AAFF fstp dword ptr [esp + 0x104]
0049AB06 fldz 
0049AB08 fstp dword ptr [esp + 0x108]
0049AB0F movzx eax, byte ptr [esi + 0x104]
0049AB16 fld dword ptr [esi + 0xf0]
0049AB1C fadd qword ptr [0x85bbc8]
0049AB22 movsx edx, al
0049AB25 imul edx, edx, 0x32
0049AB28 fstp dword ptr [esp + 0x24]
; GameAction 508, entry 0049AFC1
0049AFC1 mov edi, 5
0049AFC6 fstp st(0)
0049AFC8 cmp word ptr [esi + 0x13e], di
0049AFCF jne 0x49afdd
0049AFD1 mov ecx, esi
0049AFD3 call 0x487ca0
0049AFD8 mov edx, 1
0049AFDD mov byte ptr [esi + 0x18c], 4
0049AFE4 cmp word ptr [esi + 0x13e], dx
0049AFEB jg 0x49affd
0049AFED cmp dword ptr [esi + 0x764], 0
0049AFF4 jne 0x49affd
0049AFF6 mov byte ptr [esi + 0x7f4], 0
0049AFFD movzx eax, word ptr [esi + 0x13e]
0049B004 cmp ax, di
0049B007 jge 0x49b03c
0049B009 cmp ax, 4
0049B00D jne 0x49b02d
0049B00F fld dword ptr [0x85bc6c]
0049B015 fstp dword ptr [esi + 0x100]
0049B01B fld dword ptr [esi + 0xf8]
0049B021 fsub qword ptr [0x85b848]
0049B027 fstp dword ptr [esi + 0xf8]
0049B02D mov ecx, esi
0049B02F call 0x487ea0
0049B034 test al, al
0049B036 jne 0x49a820
0049B03C mov ebp, 2
0049B041 cmp word ptr [esi + 0x13e], bp
0049B048 lea ebx, [ebp - 1]
0049B04B jne 0x49b694
0049B051 cmp word ptr [esi + 0x142], 0
0049B059 jne 0x49b694
0049B05F cmp word ptr [esi + 0x140], bx
0049B066 jne 0x49b694
0049B06C push 0x78
0049B06E push 0xc8
0049B073 mov ecx, esi
0049B075 call 0x47a9e0
0049B07A push 0x32
0049B07C mov ecx, esi
0049B07E mov dword ptr [esi + 0x190], ebx
0049B084 call 0x487870
0049B089 push ebp
0049B08A mov ecx, esi
0049B08C call 0x464980
0049B091 cmp word ptr [esi + 0x7d6], 0
0049B099 movsx ecx, byte ptr [esi + 0x6a8]
0049B0A0 mov dword ptr [esp + 0x18], ecx
0049B0A4 fild dword ptr [esp + 0x18]
0049B0A8 fsub qword ptr [0x8677c8]
0049B0AE fstp dword ptr [esp + 0x30]
0049B0B2 jne 0x49b234
0049B0B8 fld dword ptr [0x86782c]
0049B0BE push 3
0049B0C0 fstp dword ptr [esp + 0x140]
0049B0C7 lea edx, [esp + 0x140]
0049B0CE fld dword ptr [esp + 0x34]
0049B0D2 push edx
0049B0D3 fadd qword ptr [0x859ef8]
0049B0D9 push ebx
0049B0DA mov ecx, esi
0049B0DC fstp dword ptr [esp + 0x20]
0049B0E0 fld dword ptr [esp + 0x20]
0049B0E4 fstp dword ptr [esp + 0x14c]
0049B0EB fldz 
0049B0ED fstp dword ptr [esp + 0x150]
0049B0F4 movzx eax, byte ptr [esi + 0x104]
0049B0FB fld dword ptr [esi + 0xf0]
0049B101 fadd qword ptr [0x85bbc8]
0049B107 push eax
0049B108 movsx eax, al
0049B10B imul eax, eax, 0x32
0049B10E fstp dword ptr [esp + 0x28]
0049B112 fld dword ptr [esp + 0x28]
0049B116 sub esp, 8
0049B119 mov dword ptr [esp + 0x30], eax
0049B11D fstp dword ptr [esp + 4]
0049B121 fild dword ptr [esp + 0x30]
0049B125 fadd dword ptr [esi + 0xec]
0049B12B fstp dword ptr [esp + 0x30]
0049B12F fld dword ptr [esp + 0x30]
0049B133 fstp dword ptr [esp]
0049B136 push 0x32b
0049B13B call 0x46eb30
0049B140 fldz 
0049B142 fst dword ptr [esp + 0x13c]
0049B149 push 3
0049B14B fld dword ptr [esp + 0x34]
0049B14F lea ecx, [esp + 0x140]
0049B156 fadd qword ptr [0x867830]
0049B15C push ecx
0049B15D push ebx
0049B15E mov ecx, esi
0049B160 fstp dword ptr [esp + 0x14c]
0049B167 fstp dword ptr [esp + 0x150]
0049B16E movzx eax, byte ptr [esi + 0x104]
0049B175 fld dword ptr [esi + 0xf0]
0049B17B movsx edx, al
0049B17E fadd qword ptr [0x85bbc8]
0049B184 imul edx, edx, 0x32
0049B187 fstp dword ptr [esp + 0x24]
0049B18B fld dword ptr [esp + 0x24]
0049B18F push eax
0049B190 sub esp, 8
0049B193 mov dword ptr [esp + 0x30], edx
0049B197 fstp dword ptr [esp + 4]
0049B19B fild dword ptr [esp + 0x30]
0049B19F fadd dword ptr [esi + 0xec]
0049B1A5 fstp dword ptr [esp + 0x30]
0049B1A9 fld dword ptr [esp + 0x30]
0049B1AD fstp dword ptr [esp]
0049B1B0 push 0x32b
0049B1B5 call 0x46eb30
0049B1BA fld dword ptr [0x85b908]
0049B1C0 fstp dword ptr [esp + 0x13c]
0049B1C7 push 3
0049B1C9 fld dword ptr [esp + 0x18]
0049B1CD lea ecx, [esp + 0x140]
0049B1D4 fstp dword ptr [esp + 0x144]
0049B1DB push ecx
0049B1DC fldz 
0049B1DE push ebx
0049B1DF fstp dword ptr [esp + 0x150]
0049B1E6 fld dword ptr [esi + 0xf0]
0049B1EC movzx eax, byte ptr [esi + 0x104]
0049B1F3 fadd qword ptr [0x85bbc8]
0049B1F9 push eax
0049B1FA movsx edx, al
0049B1FD fstp dword ptr [esp + 0x28]
0049B201 sub esp, 8
0049B204 imul edx, edx, 0x32
0049B207 fld dword ptr [esp + 0x30]
0049B20B fstp dword ptr [esp + 4]
0049B20F mov dword ptr [esp + 0x30], edx
0049B213 fild dword ptr [esp + 0x30]
0049B217 mov ecx, esi
0049B219 fadd dword ptr [esi + 0xec]
0049B21F fstp dword ptr [esp + 0x30]
0049B223 fld dword ptr [esp + 0x30]
0049B227 fstp dword ptr [esp]
0049B22A push 0x32b
0049B22F call 0x46eb30
0049B234 cmp word ptr [esi + 0x7d6], bx
0049B23B jne 0x49b445
0049B241 fld dword ptr [0x85b3b0]
0049B247 push 3
0049B249 fstp dword ptr [esp + 0xe0]
0049B250 lea ecx, [esp + 0xe0]
0049B257 fld dword ptr [esp + 0x34]
0049B25B push ecx
0049B25C fadd qword ptr [0x867830]
0049B262 push ebx
0049B263 mov ecx, esi
0049B265 fstp dword ptr [esp + 0x20]
0049B269 fld dword ptr [esp + 0x20]
0049B26D fstp dword ptr [esp + 0xec]
0049B274 fldz 
0049B276 fstp dword ptr [esp + 0xf0]
0049B27D movzx eax, byte ptr [esi + 0x104]
0049B284 fld dword ptr [esi + 0xf0]
0049B28A fadd qword ptr [0x85bbc8]
0049B290 movsx edx, al
0049B293 imul edx, edx, 0x32
0049B296 fstp dword ptr [esp + 0x24]
0049B29A fld dword ptr [esp + 0x24]
0049B29E push eax
0049B29F sub esp, 8
0049B2A2 mov dword ptr [esp + 0x30], edx
0049B2A6 fstp dword ptr [esp + 4]
0049B2AA fild dword ptr [esp + 0x30]
0049B2AE fadd dword ptr [esi + 0xec]
0049B2B4 fstp dword ptr [esp + 0x30]
0049B2B8 fld dword ptr [esp + 0x30]
0049B2BC fstp dword ptr [esp]
0049B2BF push 0x32b
0049B2C4 call 0x46eb30
0049B2C9 fld dword ptr [0x85b870]
0049B2CF fstp dword ptr [esp + 0xdc]
0049B2D6 push 3
0049B2D8 fld dword ptr [esp + 0x34]
0049B2DC lea ecx, [esp + 0xe0]
0049B2E3 fadd qword ptr [0x857dc0]
0049B2E9 push ecx
0049B2EA push ebx
0049B2EB mov ecx, esi
0049B2ED fstp dword ptr [esp + 0x38]
0049B2F1 fld dword ptr [esp + 0x38]
0049B2F5 fstp dword ptr [esp + 0xec]
0049B2FC fldz 
0049B2FE fstp dword ptr [esp + 0xf0]
0049B305 movzx eax, byte ptr [esi + 0x104]
0049B30C fld dword ptr [esi + 0xf0]
0049B312 fadd qword ptr [0x85bbc8]
0049B318 movsx edx, al
0049B31B imul edx, edx, 0x32
0049B31E fstp dword ptr [esp + 0x24]
0049B322 fld dword ptr [esp + 0x24]
0049B326 push eax
0049B327 sub esp, 8
0049B32A mov dword ptr [esp + 0x30], edx
0049B32E fstp dword ptr [esp + 4]
0049B332 fild dword ptr [esp + 0x30]
0049B336 fadd dword ptr [esi + 0xec]
0049B33C fstp dword ptr [esp + 0x30]
0049B340 fld dword ptr [esp + 0x30]

00498d25 fstp dword ptr [esp]
00498d28 push 0x3e
00498d2a mov ecx, esi
00498d2c call 0x438ce0
00498d31 mov byte ptr [esi + 0x7f4], 0
00498d38 cmp byte ptr [esi + 0x7f4], 0
00498d3f jne 0x498d53
00498d41 cmp dword ptr [esi + 0x144], 8
00498d48 jl 0x498d53
00498d4a mov edx, dword ptr [esi]
00498d4c mov eax, dword ptr [edx + 0x14]
00498d4f mov ecx, esi
00498d51 call eax
00498d53 cmp word ptr [esi + 0x13e], 3
00498d5b jne 0x4a3dcc
00498d61 movsx eax, word ptr [esi + 0x7d6]
00498d68 add eax, ebp
00498d6a lea ecx, [eax + eax*4]
00498d6d add ecx, ecx
00498d6f cmp dword ptr [esi + 0x144], ecx
00498d75 jle 0x4a3dcc
00498d7b mov edx, dword ptr [esi]
00498d7d mov eax, dword ptr [edx + 0x14]
00498d80 mov ecx, esi
00498d82 call eax
00498d84 pop edi
00498d85 pop esi
00498d86 pop ebp
00498d87 pop ebx
00498d88 mov esp, ebp
00498d8a pop ebp
00498d8b ret 
004992ea cmp word ptr [esi + 0x13e], 5
004992f2 fstp st(0)
004992f4 jne 0x499302
004992f6 mov ecx, esi
004992f8 call 0x487ca0
004992fd mov edx, 1
00499302 mov byte ptr [esi + 0x18c], 0
00499309 cmp word ptr [esi + 0x13e], dx
00499310 jg 0x499322
00499312 cmp dword ptr [esi + 0x764], 0
00499319 jne 0x499322
0049931b mov byte ptr [esi + 0x7f4], 0
00499322 movzx eax, word ptr [esi + 0x13e]
00499329 cmp ax, 5
0049932d jge 0x499362
0049932f cmp ax, 4
00499333 jne 0x499353
00499335 fld dword ptr [0x85bc6c]
0049933b fstp dword ptr [esi + 0x100]
00499341 fld dword ptr [esi + 0xf8]
00499347 fsub qword ptr [0x85b848]
0049934d fstp dword ptr [esi + 0xf8]
00499353 mov ecx, esi
00499355 call 0x487ea0
0049935a test al, al
0049935c jne 0x498e00
00499362 cmp word ptr [esi + 0x13e], 2
0049936a jne 0x49973b
00499370 cmp word ptr [esi + 0x142], 0
00499378 jne 0x49973b

0049A7A9 mov edi, 5
0049A7AE fstp st(0)
0049A7B0 cmp word ptr [esi + 0x13e], di
0049A7B7 jne 0x49a7c5
0049A7B9 mov ecx, esi
0049A7BB call 0x487ca0
0049A7C0 mov edx, 1
0049A7C5 mov byte ptr [esi + 0x18c], 4
0049A7CC cmp word ptr [esi + 0x13e], dx
0049A7D3 jg 0x49a7e5
0049A7D5 cmp dword ptr [esi + 0x760], 0
0049A7DC jne 0x49a7e5
0049A7DE mov byte ptr [esi + 0x7f4], 0
0049A7E5 movzx eax, word ptr [esi + 0x13e]
0049A7EC cmp ax, di
0049A7EF jge 0x49a846
0049A7F1 cmp ax, 4
0049A7F5 jne 0x49a815
0049A7F7 fld dword ptr [0x85bc6c]
0049A7FD fstp dword ptr [esi + 0x100]
0049A803 fld dword ptr [esi + 0xf8]
0049A809 fsub qword ptr [0x85b848]
0049A80F fstp dword ptr [esi + 0xf8]
0049A815 mov ecx, esi
0049A817 call 0x487ea0
0049A81C test al, al
0049A81E je 0x49a846
0049A820 mov ecx, esi
0049A822 call 0x4636b0
0049A827 mov ecx, esi
0049A829 call 0x4397f0
0049A82E fstp dword ptr [esi + 0xf0]
0049A834 mov edx, dword ptr [esi]
0049A836 mov eax, dword ptr [edx + 0xc]
0049A839 push edi
0049A83A mov ecx, esi
0049A83C call eax
0049A83E pop edi
0049A83F pop esi
0049A840 pop ebp
0049A841 pop ebx
0049A842 mov esp, ebp
0049A844 pop ebp
0049A845 ret 
0049A846 mov ebp, 2
0049A84B cmp word ptr [esi + 0x13e], bp
0049A852 lea ebx, [ebp - 1]
0049A855 jne 0x49ae9e
0049A85B cmp word ptr [esi + 0x142], 0
0049A863 jne 0x49ae9e
0049A869 cmp word ptr [esi + 0x140], bx
0049A870 jne 0x49ae9e
0049A876 push 0x78
0049A878 push 0xc8
0049A87D mov ecx, esi
0049A87F call 0x47a9e0
0049A884 push 0x32
0049A886 mov ecx, esi
0049A888 mov dword ptr [esi + 0x190], ebx
0049A88E call 0x487870
0049A893 push ebp
0049A894 mov ecx, esi
0049A896 call 0x464980
0049A89B cmp word ptr [esi + 0x7d6], 0
0049A8A3 movsx ecx, byte ptr [esi + 0x6a8]
0049A8AA mov dword ptr [esp + 0x18], ecx
0049A8AE fild dword ptr [esp + 0x18]
0049A8B2 fsub qword ptr [0x8677c8]
0049A8B8 fstp dword ptr [esp + 0x30]
0049A8BC jne 0x49aa3e
0049A8C2 fld dword ptr [0x86782c]
0049A8C8 push 3
0049A8CA fstp dword ptr [esp + 0x158]
0049A8D1 lea edx, [esp + 0x158]
0049A8D8 fld dword ptr [esp + 0x34]
0049A8DC push edx
0049A8DD fadd qword ptr [0x85bbb0]
0049A8E3 push ebx
0049A8E4 mov ecx, esi
0049A8E6 fstp dword ptr [esp + 0x20]
0049A8EA fld dword ptr [esp + 0x20]
0049A8EE fstp dword ptr [esp + 0x164]
0049A8F5 fldz 
0049A8F7 fstp dword ptr [esp + 0x168]
0049A8FE movzx eax, byte ptr [esi + 0x104]
0049A905 fld dword ptr [esi + 0xf0]
0049A90B fadd qword ptr [0x85bbc8]
0049A911 push eax
0049A912 movsx eax, al
0049A915 imul eax, eax, 0x32
0049A918 fstp dword ptr [esp + 0x28]
0049A91C fld dword ptr [esp + 0x28]
0049A920 sub esp, 8
0049A923 mov dword ptr [esp + 0x30], eax
0049A927 fstp dword ptr [esp + 4]
0049A92B fild dword ptr [esp + 0x30]
0049A92F fadd dword ptr [esi + 0xec]
0049A935 fstp dword ptr [esp + 0x30]
0049A939 fld dword ptr [esp + 0x30]
0049A93D fstp dword ptr [esp]
0049A940 push 0x32b
0049A945 call 0x46eb30
0049A94A fldz 
0049A94C fst dword ptr [esp + 0x154]
0049A953 push 3
0049A955 fld dword ptr [esp + 0x34]
0049A959 lea ecx, [esp + 0x158]
0049A960 fadd qword ptr [0x859b00]
0049A966 push ecx
0049A967 push ebx
0049A968 mov ecx, esi
0049A96A fstp dword ptr [esp + 0x164]
0049A971 fstp dword ptr [esp + 0x168]
0049A978 movzx eax, byte ptr [esi + 0x104]
0049A97F fld dword ptr [esi + 0xf0]
0049A985 movsx edx, al
0049A988 fadd qword ptr [0x85bbc8]
0049A98E imul edx, edx, 0x32
0049A991 fstp dword ptr [esp + 0x24]
0049A995 fld dword ptr [esp + 0x24]
0049A999 push eax
0049A99A sub esp, 8
0049A99D mov dword ptr [esp + 0x30], edx
0049A9A1 fstp dword ptr [esp + 4]
0049A9A5 fild dword ptr [esp + 0x30]
0049A9A9 fadd dword ptr [esi + 0xec]
0049A9AF fstp dword ptr [esp + 0x30]
0049A9B3 fld dword ptr [esp + 0x30]
0049A9B7 fstp dword ptr [esp]
0049A9BA push 0x32b
0049A9BF call 0x46eb30
0049A9C4 fld dword ptr [0x85b908]
0049A9CA fstp dword ptr [esp + 0x154]
0049A9D1 push 3
0049A9D3 fld dword ptr [esp + 0x18]
0049A9D7 lea ecx, [esp + 0x158]
0049A9DE fstp dword ptr [esp + 0x15c]
0049A9E5 push ecx
0049A9E6 fldz 
0049A9E8 push ebx
0049A9E9 fstp dword ptr [esp + 0x168]
0049A9F0 fld dword ptr [esi + 0xf0]
0049A9F6 movzx eax, byte ptr [esi + 0x104]
0049A9FD fadd qword ptr [0x85bbc8]
0049AA03 push eax
0049AA04 movsx edx, al
0049AA07 fstp dword ptr [esp + 0x28]
0049AA0B sub esp, 8
0049AA0E imul edx, edx, 0x32
0049AA11 fld dword ptr [esp + 0x30]
0049AA15 fstp dword ptr [esp + 4]
0049AA19 mov dword ptr [esp + 0x30], edx
0049AA1D fild dword ptr [esp + 0x30]
0049AA21 mov ecx, esi
0049AA23 fadd dword ptr [esi + 0xec]
0049AA29 fstp dword ptr [esp + 0x30]
0049AA2D fld dword ptr [esp + 0x30]
0049AA31 fstp dword ptr [esp]
0049AA34 push 0x32b
0049AA39 call 0x46eb30
0049AA3E cmp word ptr [esi + 0x7d6], bx
0049AA45 jne 0x49ac4f
0049AA4B fld dword ptr [0x85b3b0]
0049AA51 push 3
0049AA53 fstp dword ptr [esp + 0xf8]
0049AA5A lea ecx, [esp + 0xf8]
0049AA61 fld dword ptr [esp + 0x34]
0049AA65 push ecx
0049AA66 fadd qword ptr [0x859b00]
0049AA6C push ebx
0049AA6D mov ecx, esi
0049AA6F fstp dword ptr [esp + 0x20]
0049AA73 fld dword ptr [esp + 0x20]
0049AA77 fstp dword ptr [esp + 0x104]
0049AA7E fldz 
0049AA80 fstp dword ptr [esp + 0x108]
0049AA87 movzx eax, byte ptr [esi + 0x104]
0049AA8E fld dword ptr [esi + 0xf0]
0049AA94 fadd qword ptr [0x85bbc8]
0049AA9A movsx edx, al
0049AA9D imul edx, edx, 0x32
0049AAA0 fstp dword ptr [esp + 0x24]
0049AAA4 fld dword ptr [esp + 0x24]
0049AAA8 push eax
0049AAA9 sub esp, 8
0049AAAC mov dword ptr [esp + 0x30], edx
0049AAB0 fstp dword ptr [esp + 4]
0049AAB4 fild dword ptr [esp + 0x30]
0049AAB8 fadd dword ptr [esi + 0xec]
0049AABE fstp dword ptr [esp + 0x30]
0049AAC2 fld dword ptr [esp + 0x30]
0049AAC6 fstp dword ptr [esp]
0049AAC9 push 0x32b
0049AACE call 0x46eb30
0049AAD3 fld dword ptr [0x85b870]
0049AAD9 fstp dword ptr [esp + 0xf4]
0049AAE0 push 3
0049AAE2 fld dword ptr [esp + 0x34]
0049AAE6 lea ecx, [esp + 0xf8]
0049AAED fadd qword ptr [0x85bba8]
0049AAF3 push ecx
0049AAF4 push ebx
0049AAF5 mov ecx, esi
0049AAF7 fstp dword ptr [esp + 0x38]
0049AAFB fld dword ptr [esp + 0x38]
0049AAFF fstp dword ptr [esp + 0x104]
0049AB06 fldz 
0049AB08 fstp dword ptr [esp + 0x108]
0049AB0F movzx eax, byte ptr [esi + 0x104]
0049AB16 fld dword ptr [esi + 0xf0]
0049AB1C fadd qword ptr [0x85bbc8]
0049AB22 movsx edx, al
0049AB25 imul edx, edx, 0x32
0049AB28 fstp dword ptr [esp + 0x24]
0049AB2C fld dword ptr [esp + 0x24]
0049AB30 push eax
0049AB31 sub esp, 8
0049AB34 mov dword ptr [esp + 0x30], edx
0049AB38 fstp dword ptr [esp + 4]
0049AB3C fild dword ptr [esp + 0x30]
0049AB40 fadd dword ptr [esi + 0xec]
0049AB46 fstp dword ptr [esp + 0x30]
0049AB4A fld dword ptr [esp + 0x30]
0049AB4E fstp dword ptr [esp]
0049AB51 push 0x32b
0049AB56 call 0x46eb30
0049AB5B fld dword ptr [0x85b858]
0049AB61 fstp dword ptr [esp + 0xf4]
0049AB68 push 3
0049AB6A fld dword ptr [esp + 0x30]
0049AB6E lea ecx, [esp + 0xf8]
0049AB75 fstp dword ptr [esp + 0xfc]
0049AB7C push ecx
0049AB7D fldz 
0049AB7F push ebx
0049AB80 fstp dword ptr [esp + 0x108]
0049AB87 fld dword ptr [esi + 0xf0]
0049AB8D movzx eax, byte ptr [esi + 0x104]
0049AB94 fadd qword ptr [0x85bbc8]
0049AB9A push eax
0049AB9B sub esp, 8
0049AB9E fstp dword ptr [esp + 0x30]
0049ABA2 fld dword ptr [esp + 0x30]
0049ABA6 movsx edx, al
0049ABA9 fstp dword ptr [esp + 4]
0049ABAD imul edx, edx, 0x32
0049ABB0 mov dword ptr [esp + 0x30], edx
0049ABB4 mov ecx, esi
0049ABB6 fild dword ptr [esp + 0x30]
0049ABBA fadd dword ptr [esi + 0xec]
0049ABC0 fstp dword ptr [esp + 0x30]
0049ABC4 fld dword ptr [esp + 0x30]
0049ABC8 fstp dword ptr [esp]
0049ABCB push 0x32b
0049ABD0 call 0x46eb30
0049ABD5 fld dword ptr [0x85b9e8]
0049ABDB fstp dword ptr [esp + 0xf4]
0049ABE2 push 3
0049ABE4 fld dword ptr [esp + 0x18]
0049ABE8 lea ecx, [esp + 0xf8]
0049ABEF fstp dword ptr [esp + 0xfc]
0049ABF6 push ecx
0049ABF7 fldz 
0049ABF9 push ebx
0049ABFA fstp dword ptr [esp + 0x108]
0049AC01 mov ecx, esi
0049AC03 movzx eax, byte ptr [esi + 0x104]
0049AC0A fld dword ptr [esi + 0xf0]
0049AC10 fadd qword ptr [0x85bbc8]
0049AC16 movsx edx, al
0049AC19 imul edx, edx, 0x32
0049AC1C fstp dword ptr [esp + 0x24]
0049AC20 fld dword ptr [esp + 0x24]
0049AC24 push eax
0049AC25 sub esp, 8
0049AC28 mov dword ptr [esp + 0x30], edx
0049AC2C fstp dword ptr [esp + 4]
0049AC30 fild dword ptr [esp + 0x30]
0049AC34 fadd dword ptr [esi + 0xec]
0049AC3A fstp dword ptr [esp + 0x30]
0049AC3E fld dword ptr [esp + 0x30]
0049AC42 fstp dword ptr [esp]
0049AC45 push 0x32b
0049AC4A call 0x46eb30
0049AC4F cmp word ptr [esi + 0x7d6], bp
0049AC56 jne 0x49ae9e
0049AC5C fld dword ptr [0x85ae94]
0049AC62 push 3
0049AC64 fstp dword ptr [esp + 0x38]
0049AC68 lea ecx, [esp + 0x38]
0049AC6C fld dword ptr [esp + 0x34]
0049AC70 push ecx
0049AC71 fadd qword ptr [0x85bba0]
0049AC77 push ebx
0049AC78 mov ecx, esi
0049AC7A fstp dword ptr [esp + 0x20]
0049AC7E fld dword ptr [esp + 0x20]
0049AC82 fstp dword ptr [esp + 0x44]
0049AC86 fldz 
0049AC88 fstp dword ptr [esp + 0x48]
0049AC8C movzx eax, byte ptr [esi + 0x104]
0049AC93 fld dword ptr [esi + 0xf0]
0049AC99 fadd qword ptr [0x85bbc8]
0049AC9F movsx edx, al
0049ACA2 imul edx, edx, 0x32
0049ACA5 fstp dword ptr [esp + 0x24]
0049ACA9 fld dword ptr [esp + 0x24]
0049ACAD push eax
0049ACAE sub esp, 8
0049ACB1 mov dword ptr [esp + 0x30], edx
0049ACB5 fstp dword ptr [esp + 4]
0049ACB9 fild dword ptr [esp + 0x30]
0049ACBD fadd dword ptr [esi + 0xec]
0049ACC3 fstp dword ptr [esp + 0x30]
0049ACC7 fld dword ptr [esp + 0x30]
0049ACCB fstp dword ptr [esp]
0049ACCE push 0x32b
0049ACD3 call 0x46eb30
0049ACD8 fld dword ptr [0x86782c]
0049ACDE fstp dword ptr [esp + 0x34]
0049ACE2 push 3
0049ACE4 fld dword ptr [esp + 0x34]
0049ACE8 lea ecx, [esp + 0x38]
0049ACEC fadd qword ptr [0x85bba8]
0049ACF2 push ecx
0049ACF3 push ebx
0049ACF4 mov ecx, esi
0049ACF6 fstp dword ptr [esp + 0x38]
0049ACFA fld dword ptr [esp + 0x38]
0049ACFE fstp dword ptr [esp + 0x44]
0049AD02 fldz 
0049AD04 fstp dword ptr [esp + 0x48]
0049AD08 movzx eax, byte ptr [esi + 0x104]
0049AD0F fld dword ptr [esi + 0xf0]
0049AD15 fadd qword ptr [0x85bbc8]
0049AD1B movsx edx, al
0049AD1E imul edx, edx, 0x32
0049AD21 fstp dword ptr [esp + 0x24]
0049AD25 fld dword ptr [esp + 0x24]
0049AD29 push eax
0049AD2A sub esp, 8
0049AD2D mov dword ptr [esp + 0x30], edx
0049AD31 fstp dword ptr [esp + 4]
0049AD35 fild dword ptr [esp + 0x30]
0049AD39 fadd dword ptr [esi + 0xec]
0049AD3F fstp dword ptr [esp + 0x30]
0049AD43 fld dword ptr [esp + 0x30]
0049AD47 fstp dword ptr [esp]
0049AD4A push 0x32b
0049AD4F call 0x46eb30
0049AD54 fldz 
0049AD56 fst dword ptr [esp + 0x34]
0049AD5A push 3
0049AD5C fld dword ptr [esp + 0x34]
0049AD60 lea ecx, [esp + 0x38]
0049AD64 fadd qword ptr [0x85bb98]
0049AD6A push ecx
0049AD6B push ebx
0049AD6C fstp dword ptr [esp + 0x44]
0049AD70 fstp dword ptr [esp + 0x48]
0049AD74 movzx eax, byte ptr [esi + 0x104]
0049AD7B fld dword ptr [esi + 0xf0]
0049AD81 push eax
0049AD82 fadd qword ptr [0x85bbc8]
0049AD88 sub esp, 8
0049AD8B fstp dword ptr [esp + 0x30]
0049AD8F fld dword ptr [esp + 0x30]
0049AD93 movsx edx, al
0049AD96 fstp dword ptr [esp + 4]
0049AD9A imul edx, edx, 0x32
0049AD9D mov dword ptr [esp + 0x30], edx
0049ADA1 mov ecx, esi
0049ADA3 fild dword ptr [esp + 0x30]
0049ADA7 fadd dword ptr [esi + 0xec]
0049ADAD fstp dword ptr [esp + 0x30]
0049ADB1 fld dword ptr [esp + 0x30]
0049ADB5 fstp dword ptr [esp]
0049ADB8 push 0x32b
0049ADBD call 0x46eb30
0049ADC2 fld dword ptr [0x85b908]
0049ADC8 fstp dword ptr [esp + 0x34]
0049ADCC push 3
0049ADCE fld dword ptr [esp + 0x30]
0049ADD2 lea ecx, [esp + 0x38]
0049ADD6 fstp dword ptr [esp + 0x3c]
0049ADDA push ecx
0049ADDB fldz 
0049ADDD push ebx
0049ADDE fstp dword ptr [esp + 0x48]
0049ADE2 mov ecx, esi
0049ADE4 movzx eax, byte ptr [esi + 0x104]
0049ADEB fld dword ptr [esi + 0xf0]
0049ADF1 fadd qword ptr [0x85bbc8]
0049ADF7 movsx edx, al
0049ADFA imul edx, edx, 0x32
0049ADFD fstp dword ptr [esp + 0x24]
0049AE01 fld dword ptr [esp + 0x24]
0049AE05 push eax
0049AE06 sub esp, 8
0049AE09 mov dword ptr [esp + 0x30], edx
0049AE0D fstp dword ptr [esp + 4]
0049AE11 fild dword ptr [esp + 0x30]
0049AE15 fadd dword ptr [esi + 0xec]
0049AE1B fstp dword ptr [esp + 0x30]
0049AE1F fld dword ptr [esp + 0x30]
0049AE23 fstp dword ptr [esp]
0049AE26 push 0x32b
0049AE2B call 0x46eb30
0049AE30 fld dword ptr [0x85b9e0]
0049AE36 fstp dword ptr [esp + 0x34]
0049AE3A push 3
0049AE3C fld dword ptr [esp + 0x18]
0049AE40 lea ecx, [esp + 0x38]
0049AE44 fstp dword ptr [esp + 0x3c]
0049AE48 push ecx
0049AE49 fldz 
0049AE4B push ebx
0049AE4C fstp dword ptr [esp + 0x48]
0049AE50 mov ecx, esi
0049AE52 movzx eax, byte ptr [esi + 0x104]
0049AE59 fld dword ptr [esi + 0xf0]
0049AE5F fadd qword ptr [0x85bbc8]
0049AE65 movsx edx, al
0049AE68 imul edx, edx, 0x32
0049AE6B fstp dword ptr [esp + 0x24]
0049AE6F fld dword ptr [esp + 0x24]
0049AE73 push eax
0049AE74 sub esp, 8
0049AE77 mov dword ptr [esp + 0x30], edx
0049AE7B fstp dword ptr [esp + 4]
0049AE7F fild dword ptr [esp + 0x30]
0049AE83 fadd dword ptr [esi + 0xec]
0049AE89 fstp dword ptr [esp + 0x30]
0049AE8D fld dword ptr [esp + 0x30]
0049AE91 fstp dword ptr [esp]
0049AE94 push 0x32b
0049AE99 call 0x46eb30
0049AE9E mov ecx, esi
0049AEA0 call 0x438c60
0049AEA5 test al, al
0049AEA7 je 0x49aeb4
0049AEA9 mov eax, dword ptr [esi]
0049AEAB mov edx, dword ptr [eax + 8]
0049AEAE push 0
0049AEB0 mov ecx, esi
0049AEB2 call edx
0049AEB4 mov eax, dword ptr [esi + 0x144]
0049AEBA test eax, eax
0049AEBC jne 0x49aedd
0049AEBE cmp word ptr [esi + 0x142], ax
0049AEC5 jne 0x49aedd
0049AEC7 cmp word ptr [esi + 0x140], ax
0049AECE jne 0x49aedd
0049AED0 cmp word ptr [esi + 0x13e], di
0049AED7 je 0x497f4f
0049AEDD cmp word ptr [esi + 0x13e], bx
0049AEE4 jne 0x498d53
0049AEEA cmp eax, 0x14
0049AEED jle 0x49af4c
0049AEEF cmp word ptr [esi + 0x7d6], 0
0049AEF7 jne 0x49af4c
0049AEF9 mov word ptr [esi + 0x7d6], bx
0049AF00 fld dword ptr [esi + 0xf0]
0049AF06 movzx eax, byte ptr [esi + 0x104]
0049AF0D fadd qword ptr [0x85bbf0]
0049AF13 push ebx
0049AF14 push eax
0049AF15 movsx eax, al
0049AF18 fstp dword ptr [esp + 0x20]
0049AF1C fld dword ptr [esp + 0x20]
0049AF20 imul eax, eax, 0x23
0049AF23 sub esp, 8
0049AF26 mov dword ptr [esp + 0x28], eax
0049AF2A mov ecx, esi
0049AF2C fstp dword ptr [esp + 4]
0049AF30 fld dword ptr [esi + 0xec]
0049AF36 fisub dword ptr [esp + 0x28]
0049AF3A fstp dword ptr [esp + 0x28]
0049AF3E fld dword ptr [esp + 0x28]
0049AF42 fstp dword ptr [esp]
0049AF45 push 0x3e
0049AF47 call 0x438ce0
0049AF4C cmp dword ptr [esi + 0x144], 0x3c
0049AF53 jle 0x49afaf
0049AF55 mov word ptr [esi + 0x7d6], bp
0049AF5C fld dword ptr [esi + 0xf0]
0049AF62 movzx eax, byte ptr [esi + 0x104]
0049AF69 fadd qword ptr [0x85bbf0]
0049AF6F movsx ecx, al
0049AF72 fstp dword ptr [esp + 0x18]
0049AF76 fld dword ptr [esp + 0x18]
0049AF7A imul ecx, ecx, 0x23
0049AF7D push ebx
0049AF7E push eax
0049AF7F sub esp, 8
0049AF82 mov dword ptr [esp + 0x28], ecx
0049AF86 mov ecx, esi
0049AF88 fstp dword ptr [esp + 4]
0049AF8C fld dword ptr [esi + 0xec]
0049AF92 fisub dword ptr [esp + 0x28]
0049AF96 fstp dword ptr [esp + 0x28]
0049AF9A fld dword ptr [esp + 0x28]
0049AF9E fstp dword ptr [esp]
0049AFA1 push 0x3e
0049AFA3 call 0x438ce0
0049AFA8 mov byte ptr [esi + 0x7f4], 0
0049AFAF cmp byte ptr [esi + 0x7f4], 0
0049AFB6 jne 0x498d53
0049AFBC jmp 0x498d4a
0049AFC1 mov edi, 5
0049AFC6 fstp st(0)
0049AFC8 cmp word ptr [esi + 0x13e], di
0049AFCF jne 0x49afdd
0049AFD1 mov ecx, esi
0049AFD3 call 0x487ca0
0049AFD8 mov edx, 1
0049AFDD mov byte ptr [esi + 0x18c], 4
0049AFE4 cmp word ptr [esi + 0x13e], dx
0049AFEB jg 0x49affd
0049AFED cmp dword ptr [esi + 0x764], 0
0049AFF4 jne 0x49affd
0049AFF6 mov byte ptr [esi + 0x7f4], 0
0049AFFD movzx eax, word ptr [esi + 0x13e]
0049B004 cmp ax, di
0049B007 jge 0x49b03c
0049B009 cmp ax, 4
0049B00D jne 0x49b02d
0049B00F fld dword ptr [0x85bc6c]
0049B015 fstp dword ptr [esi + 0x100]
0049B01B fld dword ptr [esi + 0xf8]
0049B021 fsub qword ptr [0x85b848]
0049B027 fstp dword ptr [esi + 0xf8]
0049B02D mov ecx, esi
0049B02F call 0x487ea0
0049B034 test al, al
0049B036 jne 0x49a820
0049B03C mov ebp, 2
0049B041 cmp word ptr [esi + 0x13e], bp
0049B048 lea ebx, [ebp - 1]
0049B04B jne 0x49b694
0049B051 cmp word ptr [esi + 0x142], 0
0049B059 jne 0x49b694
0049B05F cmp word ptr [esi + 0x140], bx
0049B066 jne 0x49b694
0049B06C push 0x78
0049B06E push 0xc8
0049B073 mov ecx, esi
0049B075 call 0x47a9e0
0049B07A push 0x32
0049B07C mov ecx, esi
0049B07E mov dword ptr [esi + 0x190], ebx
0049B084 call 0x487870
0049B089 push ebp
0049B08A mov ecx, esi
0049B08C call 0x464980
0049B091 cmp word ptr [esi + 0x7d6], 0
0049B099 movsx ecx, byte ptr [esi + 0x6a8]
0049B0A0 mov dword ptr [esp + 0x18], ecx
0049B0A4 fild dword ptr [esp + 0x18]
0049B0A8 fsub qword ptr [0x8677c8]
0049B0AE fstp dword ptr [esp + 0x30]
0049B0B2 jne 0x49b234
0049B0B8 fld dword ptr [0x86782c]
0049B0BE push 3
0049B0C0 fstp dword ptr [esp + 0x140]
0049B0C7 lea edx, [esp + 0x140]
0049B0CE fld dword ptr [esp + 0x34]
0049B0D2 push edx
0049B0D3 fadd qword ptr [0x859ef8]
0049B0D9 push ebx
0049B0DA mov ecx, esi
0049B0DC fstp dword ptr [esp + 0x20]
0049B0E0 fld dword ptr [esp + 0x20]
0049B0E4 fstp dword ptr [esp + 0x14c]
0049B0EB fldz 
0049B0ED fstp dword ptr [esp + 0x150]
0049B0F4 movzx eax, byte ptr [esi + 0x104]
0049B0FB fld dword ptr [esi + 0xf0]
0049B101 fadd qword ptr [0x85bbc8]
0049B107 push eax
0049B108 movsx eax, al
0049B10B imul eax, eax, 0x32
0049B10E fstp dword ptr [esp + 0x28]
0049B112 fld dword ptr [esp + 0x28]
0049B116 sub esp, 8
0049B119 mov dword ptr [esp + 0x30], eax
0049B11D fstp dword ptr [esp + 4]
0049B121 fild dword ptr [esp + 0x30]
0049B125 fadd dword ptr [esi + 0xec]
0049B12B fstp dword ptr [esp + 0x30]
0049B12F fld dword ptr [esp + 0x30]
0049B133 fstp dword ptr [esp]
0049B136 push 0x32b
0049B13B call 0x46eb30
0049B140 fldz 
0049B142 fst dword ptr [esp + 0x13c]
0049B149 push 3
0049B14B fld dword ptr [esp + 0x34]
0049B14F lea ecx, [esp + 0x140]
0049B156 fadd qword ptr [0x867830]
0049B15C push ecx
0049B15D push ebx
0049B15E mov ecx, esi
0049B160 fstp dword ptr [esp + 0x14c]
0049B167 fstp dword ptr [esp + 0x150]
0049B16E movzx eax, byte ptr [esi + 0x104]
0049B175 fld dword ptr [esi + 0xf0]
0049B17B movsx edx, al
0049B17E fadd qword ptr [0x85bbc8]
0049B184 imul edx, edx, 0x32
0049B187 fstp dword ptr [esp + 0x24]
0049B18B fld dword ptr [esp + 0x24]
0049B18F push eax
0049B190 sub esp, 8
0049B193 mov dword ptr [esp + 0x30], edx
0049B197 fstp dword ptr [esp + 4]
0049B19B fild dword ptr [esp + 0x30]
0049B19F fadd dword ptr [esi + 0xec]
0049B1A5 fstp dword ptr [esp + 0x30]
0049B1A9 fld dword ptr [esp + 0x30]
0049B1AD fstp dword ptr [esp]
0049B1B0 push 0x32b
0049B1B5 call 0x46eb30
0049B1BA fld dword ptr [0x85b908]
0049B1C0 fstp dword ptr [esp + 0x13c]
0049B1C7 push 3
0049B1C9 fld dword ptr [esp + 0x18]
0049B1CD lea ecx, [esp + 0x140]
0049B1D4 fstp dword ptr [esp + 0x144]
0049B1DB push ecx
0049B1DC fldz 
0049B1DE push ebx
0049B1DF fstp dword ptr [esp + 0x150]
0049B1E6 fld dword ptr [esi + 0xf0]
0049B1EC movzx eax, byte ptr [esi + 0x104]
0049B1F3 fadd qword ptr [0x85bbc8]
0049B1F9 push eax
0049B1FA movsx edx, al
0049B1FD fstp dword ptr [esp + 0x28]
0049B201 sub esp, 8
0049B204 imul edx, edx, 0x32
0049B207 fld dword ptr [esp + 0x30]
0049B20B fstp dword ptr [esp + 4]
0049B20F mov dword ptr [esp + 0x30], edx
0049B213 fild dword ptr [esp + 0x30]
0049B217 mov ecx, esi
0049B219 fadd dword ptr [esi + 0xec]
0049B21F fstp dword ptr [esp + 0x30]
0049B223 fld dword ptr [esp + 0x30]
0049B227 fstp dword ptr [esp]
0049B22A push 0x32b
0049B22F call 0x46eb30
0049B234 cmp word ptr [esi + 0x7d6], bx
0049B23B jne 0x49b445
0049B241 fld dword ptr [0x85b3b0]
0049B247 push 3
0049B249 fstp dword ptr [esp + 0xe0]
0049B250 lea ecx, [esp + 0xe0]
0049B257 fld dword ptr [esp + 0x34]
0049B25B push ecx
0049B25C fadd qword ptr [0x867830]
0049B262 push ebx
0049B263 mov ecx, esi
0049B265 fstp dword ptr [esp + 0x20]
0049B269 fld dword ptr [esp + 0x20]
0049B26D fstp dword ptr [esp + 0xec]
0049B274 fldz 
0049B276 fstp dword ptr [esp + 0xf0]
0049B27D movzx eax, byte ptr [esi + 0x104]
0049B284 fld dword ptr [esi + 0xf0]
0049B28A fadd qword ptr [0x85bbc8]
0049B290 movsx edx, al
0049B293 imul edx, edx, 0x32
0049B296 fstp dword ptr [esp + 0x24]
0049B29A fld dword ptr [esp + 0x24]
0049B29E push eax
0049B29F sub esp, 8
0049B2A2 mov dword ptr [esp + 0x30], edx
0049B2A6 fstp dword ptr [esp + 4]
0049B2AA fild dword ptr [esp + 0x30]
0049B2AE fadd dword ptr [esi + 0xec]
0049B2B4 fstp dword ptr [esp + 0x30]
0049B2B8 fld dword ptr [esp + 0x30]
0049B2BC fstp dword ptr [esp]
0049B2BF push 0x32b
0049B2C4 call 0x46eb30
0049B2C9 fld dword ptr [0x85b870]
0049B2CF fstp dword ptr [esp + 0xdc]
0049B2D6 push 3
0049B2D8 fld dword ptr [esp + 0x34]
0049B2DC lea ecx, [esp + 0xe0]
0049B2E3 fadd qword ptr [0x857dc0]
0049B2E9 push ecx
0049B2EA push ebx
0049B2EB mov ecx, esi
0049B2ED fstp dword ptr [esp + 0x38]
0049B2F1 fld dword ptr [esp + 0x38]
0049B2F5 fstp dword ptr [esp + 0xec]
0049B2FC fldz 
0049B2FE fstp dword ptr [esp + 0xf0]
0049B305 movzx eax, byte ptr [esi + 0x104]
0049B30C fld dword ptr [esi + 0xf0]
0049B312 fadd qword ptr [0x85bbc8]
0049B318 movsx edx, al
0049B31B imul edx, edx, 0x32
0049B31E fstp dword ptr [esp + 0x24]
0049B322 fld dword ptr [esp + 0x24]
0049B326 push eax
0049B327 sub esp, 8
0049B32A mov dword ptr [esp + 0x30], edx
0049B32E fstp dword ptr [esp + 4]
0049B332 fild dword ptr [esp + 0x30]
0049B336 fadd dword ptr [esi + 0xec]
0049B33C fstp dword ptr [esp + 0x30]
0049B340 fld dword ptr [esp + 0x30]
0049B344 fstp dword ptr [esp]
0049B347 push 0x32b
0049B34C call 0x46eb30
0049B351 fld dword ptr [0x85b858]
0049B357 fstp dword ptr [esp + 0xdc]
0049B35E push 3
0049B360 fld dword ptr [esp + 0x30]
0049B364 lea ecx, [esp + 0xe0]
0049B36B fstp dword ptr [esp + 0xe4]
0049B372 push ecx
0049B373 fldz 
0049B375 push ebx
0049B376 fstp dword ptr [esp + 0xf0]
0049B37D fld dword ptr [esi + 0xf0]
0049B383 movzx eax, byte ptr [esi + 0x104]
0049B38A fadd qword ptr [0x85bbc8]
0049B390 push eax
0049B391 sub esp, 8
0049B394 fstp dword ptr [esp + 0x30]
0049B398 fld dword ptr [esp + 0x30]
0049B39C movsx edx, al
0049B39F fstp dword ptr [esp + 4]
0049B3A3 imul edx, edx, 0x32
0049B3A6 mov dword ptr [esp + 0x30], edx
0049B3AA mov ecx, esi
0049B3AC fild dword ptr [esp + 0x30]
0049B3B0 fadd dword ptr [esi + 0xec]
0049B3B6 fstp dword ptr [esp + 0x30]
0049B3BA fld dword ptr [esp + 0x30]
0049B3BE fstp dword ptr [esp]
0049B3C1 push 0x32b
0049B3C6 call 0x46eb30
0049B3CB fld dword ptr [0x85b9e8]
0049B3D1 fstp dword ptr [esp + 0xdc]
0049B3D8 push 3
0049B3DA fld dword ptr [esp + 0x18]
0049B3DE lea ecx, [esp + 0xe0]
0049B3E5 fstp dword ptr [esp + 0xe4]
0049B3EC push ecx
0049B3ED fldz 
0049B3EF push ebx
0049B3F0 fstp dword ptr [esp + 0xf0]
0049B3F7 mov ecx, esi
0049B3F9 movzx eax, byte ptr [esi + 0x104]
0049B400 fld dword ptr [esi + 0xf0]
0049B406 fadd qword ptr [0x85bbc8]
0049B40C movsx edx, al
0049B40F imul edx, edx, 0x32
0049B412 fstp dword ptr [esp + 0x24]
0049B416 fld dword ptr [esp + 0x24]
0049B41A push eax
0049B41B sub esp, 8
0049B41E mov dword ptr [esp + 0x30], edx
0049B422 fstp dword ptr [esp + 4]
0049B426 fild dword ptr [esp + 0x30]
0049B42A fadd dword ptr [esi + 0xec]
0049B430 fstp dword ptr [esp + 0x30]
0049B434 fld dword ptr [esp + 0x30]
0049B438 fstp dword ptr [esp]
0049B43B push 0x32b
0049B440 call 0x46eb30
0049B445 cmp word ptr [esi + 0x7d6], bp
0049B44C jne 0x49b694
0049B452 fld dword ptr [0x85ae94]
0049B458 push 3
0049B45A fstp dword ptr [esp + 0x68]
0049B45E lea ecx, [esp + 0x68]
0049B462 fld dword ptr [esp + 0x34]
0049B466 push ecx
0049B467 fadd qword ptr [0x85bb90]
0049B46D push ebx
0049B46E mov ecx, esi
0049B470 fstp dword ptr [esp + 0x20]
0049B474 fld dword ptr [esp + 0x20]
0049B478 fstp dword ptr [esp + 0x74]
0049B47C fldz 
0049B47E fstp dword ptr [esp + 0x78]
0049B482 movzx eax, byte ptr [esi + 0x104]
0049B489 fld dword ptr [esi + 0xf0]
0049B48F fadd qword ptr [0x85bbc8]
0049B495 movsx edx, al
0049B498 imul edx, edx, 0x32
0049B49B fstp dword ptr [esp + 0x24]
0049B49F fld dword ptr [esp + 0x24]
0049B4A3 push eax
0049B4A4 sub esp, 8
0049B4A7 mov dword ptr [esp + 0x30], edx
0049B4AB fstp dword ptr [esp + 4]
0049B4AF fild dword ptr [esp + 0x30]
0049B4B3 fadd dword ptr [esi + 0xec]
0049B4B9 fstp dword ptr [esp + 0x30]
0049B4BD fld dword ptr [esp + 0x30]
0049B4C1 fstp dword ptr [esp]
0049B4C4 push 0x32b
0049B4C9 call 0x46eb30
0049B4CE fld dword ptr [0x86782c]
0049B4D4 fstp dword ptr [esp + 0x64]
0049B4D8 push 3
0049B4DA fld dword ptr [esp + 0x34]
0049B4DE lea ecx, [esp + 0x68]
0049B4E2 fadd qword ptr [0x857dc0]
0049B4E8 push ecx
0049B4E9 push ebx
0049B4EA mov ecx, esi
0049B4EC fstp dword ptr [esp + 0x38]
0049B4F0 fld dword ptr [esp + 0x38]
0049B4F4 fstp dword ptr [esp + 0x74]
0049B4F8 fldz 
0049B4FA fstp dword ptr [esp + 0x78]
0049B4FE movzx eax, byte ptr [esi + 0x104]
0049B505 fld dword ptr [esi + 0xf0]
0049B50B fadd qword ptr [0x85bbc8]
0049B511 movsx edx, al
0049B514 imul edx, edx, 0x32
0049B517 fstp dword ptr [esp + 0x24]
0049B51B fld dword ptr [esp + 0x24]
0049B51F push eax
0049B520 sub esp, 8
0049B523 mov dword ptr [esp + 0x30], edx
0049B527 fstp dword ptr [esp + 4]
0049B52B fild dword ptr [esp + 0x30]
0049B52F fadd dword ptr [esi + 0xec]
0049B535 fstp dword ptr [esp + 0x30]
0049B539 fld dword ptr [esp + 0x30]
0049B53D fstp dword ptr [esp]
0049B540 push 0x32b
0049B545 call 0x46eb30
0049B54A fldz 
0049B54C fst dword ptr [esp + 0x64]
0049B550 push 3
0049B552 fld dword ptr [esp + 0x34]
0049B556 lea ecx, [esp + 0x68]
0049B55A fadd qword ptr [0x85bb88]
0049B560 push ecx
0049B561 push ebx
0049B562 fstp dword ptr [esp + 0x74]
0049B566 fstp dword ptr [esp + 0x78]
0049B56A movzx eax, byte ptr [esi + 0x104]
0049B571 fld dword ptr [esi + 0xf0]
0049B577 push eax
0049B578 fadd qword ptr [0x85bbc8]
0049B57E sub esp, 8
0049B581 fstp dword ptr [esp + 0x30]
0049B585 fld dword ptr [esp + 0x30]
0049B589 movsx edx, al
0049B58C fstp dword ptr [esp + 4]
0049B590 imul edx, edx, 0x32
0049B593 mov dword ptr [esp + 0x30], edx
0049B597 mov ecx, esi
0049B599 fild dword ptr [esp + 0x30]
0049B59D fadd dword ptr [esi + 0xec]
0049B5A3 fstp dword ptr [esp + 0x30]
0049B5A7 fld dword ptr [esp + 0x30]
0049B5AB fstp dword ptr [esp]
0049B5AE push 0x32b
0049B5B3 call 0x46eb30
0049B5B8 fld dword ptr [0x85b908]
0049B5BE fstp dword ptr [esp + 0x64]
0049B5C2 push 3
0049B5C4 fld dword ptr [esp + 0x30]
0049B5C8 lea ecx, [esp + 0x68]
0049B5CC fstp dword ptr [esp + 0x6c]
0049B5D0 push ecx
0049B5D1 fldz 
0049B5D3 push ebx
0049B5D4 fstp dword ptr [esp + 0x78]
0049B5D8 mov ecx, esi
0049B5DA movzx eax, byte ptr [esi + 0x104]
0049B5E1 fld dword ptr [esi + 0xf0]
0049B5E7 fadd qword ptr [0x85bbc8]
0049B5ED movsx edx, al
0049B5F0 imul edx, edx, 0x32
0049B5F3 fstp dword ptr [esp + 0x24]
0049B5F7 fld dword ptr [esp + 0x24]
0049B5FB push eax
0049B5FC sub esp, 8
0049B5FF mov dword ptr [esp + 0x30], edx
0049B603 fstp dword ptr [esp + 4]
0049B607 fild dword ptr [esp + 0x30]
0049B60B fadd dword ptr [esi + 0xec]
0049B611 fstp dword ptr [esp + 0x30]
0049B615 fld dword ptr [esp + 0x30]
0049B619 fstp dword ptr [esp]
0049B61C push 0x32b
0049B621 call 0x46eb30
0049B626 fld dword ptr [0x85b9e0]
0049B62C fstp dword ptr [esp + 0x64]
0049B630 push 3
0049B632 fld dword ptr [esp + 0x18]
0049B636 lea ecx, [esp + 0x68]
0049B63A fstp dword ptr [esp + 0x6c]
0049B63E push ecx
0049B63F fldz 
0049B641 push ebx
0049B642 fstp dword ptr [esp + 0x78]
0049B646 mov ecx, esi
0049B648 movzx eax, byte ptr [esi + 0x104]
0049B64F fld dword ptr [esi + 0xf0]
0049B655 fadd qword ptr [0x85bbc8]
0049B65B movsx edx, al
0049B65E imul edx, edx, 0x32
0049B661 fstp dword ptr [esp + 0x24]
0049B665 fld dword ptr [esp + 0x24]
0049B669 push eax
0049B66A sub esp, 8
0049B66D mov dword ptr [esp + 0x30], edx
0049B671 fstp dword ptr [esp + 4]
0049B675 fild dword ptr [esp + 0x30]
0049B679 fadd dword ptr [esi + 0xec]
0049B67F fstp dword ptr [esp + 0x30]
0049B683 fld dword ptr [esp + 0x30]
0049B687 fstp dword ptr [esp]
0049B68A push 0x32b
0049B68F call 0x46eb30
0049B694 mov ecx, esi
0049B696 call 0x438c60
0049B69B test al, al
0049B69D je 0x49b6aa
0049B69F mov eax, dword ptr [esi]
0049B6A1 mov edx, dword ptr [eax + 8]
0049B6A4 push 0
0049B6A6 mov ecx, esi
0049B6A8 call edx
0049B6AA mov eax, dword ptr [esi + 0x144]
0049B6B0 test eax, eax
0049B6B2 jne 0x49b6d3
0049B6B4 cmp word ptr [esi + 0x142], ax
0049B6BB jne 0x49b6d3
0049B6BD cmp word ptr [esi + 0x140], ax
0049B6C4 jne 0x49b6d3
0049B6C6 cmp word ptr [esi + 0x13e], di
0049B6CD je 0x497f4f
0049B6D3 cmp word ptr [esi + 0x13e], bx
0049B6DA jne 0x498d53
0049B6E0 cmp eax, 0x14
0049B6E3 jle 0x49b742
0049B6E5 cmp word ptr [esi + 0x7d6], 0
0049B6ED jne 0x49b742
0049B6EF mov word ptr [esi + 0x7d6], bx
0049B6F6 fld dword ptr [esi + 0xf0]
0049B6FC movzx eax, byte ptr [esi + 0x104]
0049B703 fadd qword ptr [0x85bbf0]
0049B709 push ebx
0049B70A push eax
0049B70B movsx eax, al
0049B70E fstp dword ptr [esp + 0x20]
0049B712 fld dword ptr [esp + 0x20]
0049B716 imul eax, eax, 0x23
0049B719 sub esp, 8
0049B71C mov dword ptr [esp + 0x28], eax
0049B720 mov ecx, esi
0049B722 fstp dword ptr [esp + 4]
0049B726 fld dword ptr [esi + 0xec]
0049B72C fisub dword ptr [esp + 0x28]
0049B730 fstp dword ptr [esp + 0x28]
0049B734 fld dword ptr [esp + 0x28]
0049B738 fstp dword ptr [esp]
0049B73B push 0x3e
0049B73D call 0x438ce0
0049B742 cmp dword ptr [esi + 0x144], 0x3c
0049B749 jle 0x49b7a5
0049B74B mov word ptr [esi + 0x7d6], bp
0049B752 fld dword ptr [esi + 0xf0]
0049B758 movzx eax, byte ptr [esi + 0x104]
0049B75F fadd qword ptr [0x85bbf0]
0049B765 movsx ecx, al
0049B768 fstp dword ptr [esp + 0x18]
0049B76C fld dword ptr [esp + 0x18]
0049B770 imul ecx, ecx, 0x23
0049B773 push ebx
0049B774 push eax
0049B775 sub esp, 8
0049B778 mov dword ptr [esp + 0x28], ecx
0049B77C mov ecx, esi
0049B77E fstp dword ptr [esp + 4]
0049B782 fld dword ptr [esi + 0xec]
0049B788 fisub dword ptr [esp + 0x28]
0049B78C fstp dword ptr [esp + 0x28]
0049B790 fld dword ptr [esp + 0x28]
0049B794 fstp dword ptr [esp]
0049B797 push 0x3e
0049B799 call 0x438ce0
0049B79E mov byte ptr [esi + 0x7f4], 0
0049B7A5 cmp byte ptr [esi + 0x7f4], 0
0049B7AC jne 0x498d53
0049B7B2 cmp dword ptr [esi + 0x144], 0xc
0049B7B9 jmp 0x498d48
0049B7BE mov ecx, esi
