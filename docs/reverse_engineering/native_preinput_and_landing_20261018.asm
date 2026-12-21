; EXE SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e

RANGE 0046cac0 0046cd90
0046cac0 xor eax, eax
0046cac2 mov dword ptr [ecx + 0x774], eax
0046cac8 mov dword ptr [ecx + 0x778], eax
0046cace mov dword ptr [ecx + 0x77c], eax
0046cad4 mov dword ptr [ecx + 0x780], eax
0046cada mov dword ptr [ecx + 0x784], eax
0046cae0 mov dword ptr [ecx + 0x788], eax
0046cae6 mov dword ptr [ecx + 0x78c], eax
0046caec mov dword ptr [ecx + 0x790], eax
0046caf2 mov byte ptr [ecx + 0x7ac], al
0046caf8 ret 
0046caf9 int3 
0046cafa int3 
0046cafb int3 
0046cafc int3 
0046cafd int3 
0046cafe int3 
0046caff int3 
0046cb00 push ecx
0046cb01 mov eax, dword ptr [0x8971c8]
0046cb06 mov eax, dword ptr [eax + 0x34]
0046cb09 push ebp
0046cb0a xor ebp, ebp
0046cb0c cmp eax, 3
0046cb0f push esi
0046cb10 mov esi, ecx
0046cb12 ja 0x46cb39
0046cb14 jmp dword ptr [eax*4 + 0x46cc1c]
0046cb1b mov dword ptr [esi + 0x758], ebp
0046cb21 jmp 0x46cb39
0046cb23 mov dword ptr [esi + 0x758], 1
0046cb2d jmp 0x46cb39
0046cb2f mov dword ptr [esi + 0x758], 0xffffffff
0046cb39 mov ecx, dword ptr [0x8971c8]
0046cb3f mov eax, dword ptr [ecx + 0x38]
0046cb42 cmp eax, 0x10
0046cb45 je 0x46cbfa
0046cb4b cmp eax, ebp
0046cb4d jne 0x46cb6d
0046cb4f mov ecx, esi
0046cb51 call 0x4393b0
0046cb56 test al, al
0046cb58 jg 0x46cbfa
0046cb5e mov dword ptr [esi + 0x754], 0xffffffff
0046cb68 jmp 0x46cc00
0046cb6d cmp eax, 0xf
0046cb70 jne 0x46cb89
0046cb72 mov ecx, esi
0046cb74 call 0x4393b0
0046cb79 test al, al
0046cb7b jl 0x46cbfa
0046cb7d mov dword ptr [esi + 0x754], 1
0046cb87 jmp 0x46cc00
0046cb89 imul eax, eax, 0x4b0
0046cb8f mov ecx, eax
0046cb91 mov eax, 0x88888889
0046cb96 imul ecx
0046cb98 add edx, ecx
0046cb9a sar edx, 3
0046cb9d mov eax, edx
0046cb9f shr eax, 0x1f
0046cba2 lea ecx, [edx + eax + 0x28]
0046cba6 mov dword ptr [esp + 8], ecx
0046cbaa fild dword ptr [esp + 8]
0046cbae fstp dword ptr [esp + 8]
0046cbb2 fld dword ptr [esi + 0xec]
0046cbb8 fld qword ptr [0x858eb8]
0046cbbe fadd st(1), st(0)
0046cbc0 fld dword ptr [esp + 8]
0046cbc4 fcom st(2)
0046cbc6 fnstsw ax
0046cbc8 fstp st(2)
0046cbca test ah, 0x41
0046cbcd jne 0x46cbdf
0046cbcf fstp st(0)
0046cbd1 mov dword ptr [esi + 0x754], 1
0046cbdb fstp st(0)
0046cbdd jmp 0x46cc00
0046cbdf fsubr dword ptr [esi + 0xec]
0046cbe5 fcompp 
0046cbe7 fnstsw ax
0046cbe9 test ah, 0x41
0046cbec jne 0x46cbfa
0046cbee mov dword ptr [esi + 0x754], 0xffffffff
0046cbf8 jmp 0x46cc00
0046cbfa mov dword ptr [esi + 0x754], ebp
0046cc00 cmp dword ptr [esi + 0x754], ebp
0046cc06 je 0x46cc16
0046cc08 cmp dword ptr [esi + 0x758], ebp
0046cc0e jle 0x46cc16
0046cc10 mov dword ptr [esi + 0x758], ebp
0046cc16 pop esi
0046cc17 pop ebp
0046cc18 pop ecx
0046cc19 ret 
0046cc1a mov edi, edi
0046cc1c sbb ecx, ebx
0046cc1e inc esi
0046cc1f add byte ptr [ebx], ah
0046cc21 retf 
0046cc22 inc esi
0046cc23 add byte ptr [edi], ch
0046cc25 retf 
0046cc26 inc esi
0046cc27 add byte ptr [esi], dl
0046cc29 int3 
0046cc2a inc esi
0046cc2b add ah, cl
0046cc2d int3 
0046cc2e int3 
0046cc2f int3 
0046cc30 push ebx
0046cc31 mov ebx, dword ptr [esp + 0x10]
0046cc35 push ebp
0046cc36 mov ebp, dword ptr [esp + 0x10]
0046cc3a push esi
0046cc3b push edi
0046cc3c lea esp, [esp]
0046cc40 cmp ebx, dword ptr [esp + 0x28]
0046cc44 je 0x46cc87
0046cc46 mov esi, ebx
0046cc48 mov edi, ebx
0046cc4a shr esi, 3
0046cc4d and edi, 7
0046cc50 test ebp, ebp
0046cc52 jne 0x46cc59
0046cc54 call 0x81ff70
0046cc59 mov eax, dword ptr [ebp + 0x10]
0046cc5c add eax, dword ptr [ebp + 0xc]
0046cc5f cmp ebx, eax
0046cc61 jb 0x46cc68
0046cc63 call 0x81ff70
0046cc68 mov eax, dword ptr [ebp + 8]
0046cc6b cmp eax, esi
0046cc6d ja 0x46cc71
0046cc6f sub esi, eax
0046cc71 mov ecx, dword ptr [ebp + 4]
0046cc74 mov edx, dword ptr [ecx + esi*4]
0046cc77 mov eax, dword ptr [esp + 0x2c]
0046cc7b mov cx, word ptr [eax]
0046cc7e mov word ptr [edx + edi*2], cx
0046cc82 add ebx, 1
0046cc85 jmp 0x46cc40
0046cc87 pop edi
0046cc88 pop esi
0046cc89 pop ebp
0046cc8a pop ebx
0046cc8b ret 
0046cc8c int3 
0046cc8d int3 
0046cc8e int3 
0046cc8f int3 
0046cc90 sub esp, 0x30
0046cc93 mov eax, dword ptr [0x8943b8]
0046cc98 xor eax, esp
0046cc9a mov dword ptr [esp + 0x2c], eax
0046cc9e mov eax, dword ptr [ecx + 0x7bc]
0046cca4 push ebx
0046cca5 push ebp
0046cca6 push esi
0046cca7 lea esi, [ecx + 0x7b0]
0046ccad push edi
0046ccae mov edi, dword ptr [esi + 0x10]
0046ccb1 add edi, eax
0046ccb3 cmp eax, edi
0046ccb5 mov dword ptr [esp + 0x14], ecx
0046ccb9 jbe 0x46ccc0
0046ccbb call 0x81ff70
0046ccc0 movsx eax, byte ptr [esp + 0x4c]
0046ccc5 mov ecx, dword ptr [esi + 0xc]
0046ccc8 neg eax
0046ccca lea ebp, [eax + edi]
0046cccd mov eax, dword ptr [esi + 0x10]
0046ccd0 add eax, ecx
0046ccd2 cmp ebp, eax
0046ccd4 ja 0x46ccda
0046ccd6 cmp ebp, ecx
0046ccd8 jae 0x46ccdf
0046ccda call 0x81ff70
0046ccdf mov eax, dword ptr [esi + 0xc]
0046cce2 mov ebx, dword ptr [esi + 0x10]
0046cce5 add ebx, eax
0046cce7 cmp eax, ebx
0046cce9 mov dword ptr [esp + 0x18], 0
0046ccf1 mov dword ptr [esp + 0x1c], esi
0046ccf5 mov dword ptr [esp + 0x20], ebp
0046ccf9 mov dword ptr [esp + 0x24], ebx
0046ccfd jbe 0x46cd04
0046ccff call 0x81ff70
0046cd04 mov ecx, dword ptr [esp + 0x14]
0046cd08 xor eax, eax
0046cd0a cmp byte ptr [ecx + 0x104], al
0046cd10 jle 0x46cd4d
0046cd12 movsx edi, byte ptr [esp + 0x48]
0046cd17 test edi, edi
0046cd19 jle 0x46cd7c
0046cd1b mov edx, dword ptr [esp + 0x44]
0046cd1f lea ecx, [esp + 0x28]
0046cd23 sub edx, ecx
0046cd25 mov dword ptr [esp + 0x14], edx
0046cd29 jmp 0x46cd34
0046cd2b jmp 0x46cd30
0046cd2d lea ecx, [ecx]
0046cd30 mov edx, dword ptr [esp + 0x14]
0046cd34 lea ecx, [esp + eax + 0x28]
0046cd38 movsx edx, byte ptr [ecx + edx]
0046cd3c mov dl, byte ptr [edx + 0x883b08]
0046cd42 add eax, 1
0046cd45 cmp eax, edi
0046cd47 mov byte ptr [ecx], dl
0046cd49 jl 0x46cd30
0046cd4b jmp 0x46cd7c
0046cd4d movsx ecx, byte ptr [esp + 0x48]
0046cd52 test ecx, ecx
0046cd54 jle 0x46cd7c
0046cd56 mov edi, dword ptr [esp + 0x44]
0046cd5a lea ecx, [esp + 0x28]
0046cd5e sub edi, ecx
0046cd60 lea ecx, [esp + eax + 0x28]
0046cd64 movsx edx, byte ptr [ecx + edi]
0046cd68 mov dl, byte ptr [edx + 0x883adc]
0046cd6e mov byte ptr [ecx], dl
0046cd70 movsx ecx, byte ptr [esp + 0x48]
0046cd75 add eax, 1
0046cd78 cmp eax, ecx
0046cd7a jl 0x46cd60
0046cd7c mov dword ptr [esp + 0x10], 0
0046cd84 cmp esi, esi
0046cd86 je 0x46cd8d
0046cd88 call 0x81ff70
0046cd8d cmp ebp, ebx

RANGE 0046dce0 0046e050
0046dce0 cmp eax, esi
0046dce2 mov dword ptr [esp + 0x18], 0xd
0046dcea je 0x46de23
0046dcf0 push edi
0046dcf1 mov ecx, eax
0046dcf3 call 0x69c4f0
0046dcf8 jmp 0x46de25
0046dcfd push 0x930
0046dd02 call 0x81fbdc
0046dd07 add esp, 4
0046dd0a mov dword ptr [esp + 0x24], eax
0046dd0e cmp eax, esi
0046dd10 mov dword ptr [esp + 0x18], 0xe
0046dd18 je 0x46de23
0046dd1e push edi
0046dd1f mov ecx, eax
0046dd21 call 0x6c1330
0046dd26 jmp 0x46de25
0046dd2b push 0x894
0046dd30 call 0x81fbdc
0046dd35 add esp, 4
0046dd38 mov dword ptr [esp + 0x24], eax
0046dd3c cmp eax, esi
0046dd3e mov dword ptr [esp + 0x18], 0xf
0046dd46 je 0x46de23
0046dd4c push edi
0046dd4d mov ecx, eax
0046dd4f call 0x6fb830
0046dd54 jmp 0x46de25
0046dd59 push 0x894
0046dd5e call 0x81fbdc
0046dd63 add esp, 4
0046dd66 mov dword ptr [esp + 0x24], eax
0046dd6a cmp eax, esi
0046dd6c mov dword ptr [esp + 0x18], 0x10
0046dd74 je 0x46de23
0046dd7a push edi
0046dd7b mov ecx, eax
0046dd7d call 0x72e470
0046dd82 jmp 0x46de25
0046dd87 push 0x8b0
0046dd8c call 0x81fbdc
0046dd91 add esp, 4
0046dd94 mov dword ptr [esp + 0x24], eax
0046dd98 cmp eax, esi
0046dd9a mov dword ptr [esp + 0x18], 0x11
0046dda2 je 0x46de23
0046dda4 push edi
0046dda5 mov ecx, eax
0046dda7 call 0x74ca60
0046ddac jmp 0x46de25
0046ddae push 0x8a8
0046ddb3 call 0x81fbdc
0046ddb8 add esp, 4
0046ddbb mov dword ptr [esp + 0x24], eax
0046ddbf cmp eax, esi
0046ddc1 mov dword ptr [esp + 0x18], 0x12
0046ddc9 je 0x46de23
0046ddcb push edi
0046ddcc mov ecx, eax
0046ddce call 0x784190
0046ddd3 jmp 0x46de25
0046ddd5 push 0x8a8
0046ddda call 0x81fbdc
0046dddf add esp, 4
0046dde2 mov dword ptr [esp + 0x24], eax
0046dde6 cmp eax, esi
0046dde8 mov dword ptr [esp + 0x18], 0x13
0046ddf0 je 0x46de23
0046ddf2 push edi
0046ddf3 mov ecx, eax
0046ddf5 call 0x7b78c0
0046ddfa jmp 0x46de25
0046ddfc push 0x8a0
0046de01 call 0x81fbdc
0046de06 add esp, 4
0046de09 mov dword ptr [esp + 0x24], eax
0046de0d cmp eax, esi
0046de0f mov dword ptr [esp + 0x18], 0x14
0046de17 je 0x46de23
0046de19 push edi
0046de1a mov ecx, eax
0046de1c call 0x7ec4c0
0046de21 jmp 0x46de25
0046de23 xor eax, eax
0046de25 mov dword ptr [esp + 0x18], 0xffffffff
0046de2d mov esi, eax
0046de2f mov ecx, esi
0046de31 call 0x46c0b0
0046de36 mov eax, dword ptr [esp + 0x20]
0046de3a mov dword ptr [ebx + eax*4 + 0x28], esi
0046de3e mov ecx, dword ptr [edi]
0046de40 push ecx
0046de41 call 0x43df50
0046de46 mov ecx, eax
0046de48 call 0x42ee80
0046de4d mov ecx, dword ptr [esp + 0x10]
0046de51 mov dword ptr fs:[0], ecx
0046de58 pop ecx
0046de59 pop edi
0046de5a pop esi
0046de5b pop ebx
0046de5c add esp, 0xc
0046de5f ret 8
0046de62 mov edi, edi
0046de64 jge 0x46de40
0046de66 inc esi
0046de67 add byte ptr [edi - 0x2affb926], ah
0046de6d fiadd dword ptr [esi]
0046de70 xor ebx, ebx
0046de72 inc esi
0046de73 add byte ptr [edi - 0x25], bl
0046de76 inc esi
0046de77 add byte ptr [ebx], al
0046de79 fild dword ptr [esi]

RANGE 0048a470 0048a560
0048a470 push esi
0048a471 mov esi, ecx
0048a473 movsx eax, byte ptr [esi + 0x49b]
0048a47a cmp eax, dword ptr [esp + 0x10]
0048a47e jge 0x48a554
0048a484 cmp word ptr [esi + 0x13c], 0xcb
0048a48d jne 0x48a4a0
0048a48f movsx ecx, word ptr [esi + 0x13e]
0048a496 cmp ecx, dword ptr [esp + 0x14]
0048a49a jl 0x48a554
0048a4a0 mov eax, dword ptr [esi + 0x7c4]
0048a4a6 test al, 2
0048a4a8 je 0x48a4b3
0048a4aa cmp byte ptr [esi + 0x104], 1
0048a4b1 je 0x48a4c8
0048a4b3 test al, 1
0048a4b5 je 0x48a554
0048a4bb cmp byte ptr [esi + 0x104], 0xff
0048a4c2 jne 0x48a554
0048a4c8 push 0xcb
0048a4cd mov ecx, esi
0048a4cf call 0x489610
0048a4d4 movsx edx, ax
0048a4d7 cmp dword ptr [esp + 8], edx
0048a4db jle 0x48a4e4
0048a4dd cmp dword ptr [esp + 0xc], 0
0048a4e2 je 0x48a554
0048a4e4 fldz 
0048a4e6 fcom dword ptr [esi + 0xf8]
0048a4ec fnstsw ax
0048a4ee test ah, 1
0048a4f1 je 0x48a506
0048a4f3 fld dword ptr [esi + 0xf0]
0048a4f9 fcomp qword ptr [0x857b20]
0048a4ff fnstsw ax
0048a501 test ah, 0x41
0048a504 jne 0x48a552
0048a506 movzx ecx, word ptr [esi + 0x13c]
0048a50d cmp cx, 0x12b
0048a512 jle 0x48a523
0048a514 mov eax, dword ptr [esi + 0x190]
0048a51a test eax, eax
0048a51c je 0x48a523
0048a51e cmp eax, 3
0048a521 jne 0x48a52a
0048a523 cmp cx, 0x12c
0048a528 jge 0x48a552
0048a52a mov ecx, esi
0048a52c fstp dword ptr [esi + 0x12c]
0048a532 call 0x46d950
0048a537 mov eax, dword ptr [esi]
0048a539 mov edx, dword ptr [eax + 8]
0048a53c add byte ptr [esi + 0x49b], 1
0048a543 push 0xcb
0048a548 mov ecx, esi
0048a54a call edx
0048a54c mov al, 1
0048a54e pop esi
0048a54f ret 0x10
0048a552 fstp st(0)
0048a554 xor al, al
0048a556 pop esi
0048a557 ret 0x10
0048a55a int3 
0048a55b int3 
0048a55c int3 
0048a55d int3 
0048a55e int3 
0048a55f int3 

RANGE 004ae650 004ae900
004ae650 add dh, byte ptr [ebx]
004ae652 ror byte ptr [ecx + 0x6f886], 0
004ae659 mov eax, esi
004ae65b mov ecx, dword ptr [esp + 0xc]
004ae65f mov dword ptr fs:[0], ecx
004ae666 pop ecx
004ae667 pop esi
004ae668 add esp, 0x10
004ae66b ret 4
004ae66e int3 
004ae66f int3 
004ae670 sub esp, 8
004ae673 push ebx
004ae674 push esi
004ae675 mov esi, ecx
004ae677 mov eax, dword ptr [esi + 0x15c]
004ae67d movzx ecx, word ptr [eax + 0x12]
004ae681 mov edx, dword ptr [esi + 0x158]
004ae687 mov eax, dword ptr [edx + 0x4c]
004ae68a mov ebx, eax
004ae68c mov dword ptr [esp + 8], ecx
004ae690 and eax, 0x200000
004ae695 push edi
004ae696 and ebx, 0x20
004ae699 mov ecx, esi
004ae69b mov dword ptr [esp + 0x10], ebx
004ae69f mov edi, eax
004ae6a1 call 0x487890
004ae6a6 test al, al
004ae6a8 jne 0x4ae8fa
004ae6ae test ebx, ebx
004ae6b0 push ebp
004ae6b1 jne 0x4ae6bb
004ae6b3 test edi, edi
004ae6b5 je 0x4ae7c5
004ae6bb mov eax, dword ptr [esi + 0x7c8]
004ae6c1 cmp eax, 0x2bc
004ae6c6 jb 0x4ae6ee
004ae6c8 cmp eax, 0x320
004ae6cd jae 0x4ae6ee
004ae6cf movzx ecx, word ptr [esi + 0x7c8]
004ae6d6 mov eax, dword ptr [esi]
004ae6d8 mov edx, dword ptr [eax + 8]
004ae6db push ecx
004ae6dc mov ecx, esi
004ae6de call edx
004ae6e0 pop ebp
004ae6e1 pop edi
004ae6e2 mov ecx, esi
004ae6e4 pop esi
004ae6e5 pop ebx
004ae6e6 add esp, 8
004ae6e9 jmp 0x46d950
004ae6ee test ebx, ebx
004ae6f0 jne 0x4ae6fa
004ae6f2 test edi, edi
004ae6f4 je 0x4ae7c5
004ae6fa mov ecx, esi
004ae6fc call 0x439850
004ae701 cmp byte ptr [esi + 0x4c4], 0
004ae708 sete cl
004ae70b test cl, al
004ae70d je 0x4ae762
004ae70f test edi, edi
004ae711 je 0x4ae72a
004ae713 cmp word ptr [esp + 0x10], 0xa
004ae719 jl 0x4ae72a
004ae71b mov ecx, esi
004ae71d call 0x487900
004ae722 test al, al
004ae724 jne 0x4ae8f9
004ae72a mov ecx, esi
004ae72c call 0x487990
004ae731 test al, al
004ae733 jne 0x4ae8f9
004ae739 movsx ebp, word ptr [esp + 0x10]
004ae73e push edi
004ae73f push ebp
004ae740 mov ecx, esi
004ae742 call 0x489e90
004ae747 test al, al
004ae749 jne 0x4ae8f9
004ae74f push edi
004ae750 push ebp
004ae751 mov ecx, esi
004ae753 call 0x48a220
004ae758 test al, al
004ae75a jne 0x4ae8f9
004ae760 jmp 0x4ae7c5
004ae762 mov ecx, esi
004ae764 call 0x487ab0
004ae769 test al, al
004ae76b jne 0x4ae8f9
004ae771 movsx ebx, word ptr [esp + 0x10]
004ae776 xor edx, edx
004ae778 cmp dword ptr [esi + 0x52c], 0xa
004ae77f push 2
004ae781 sete dl
004ae784 mov ecx, esi
004ae786 add edx, 2
004ae789 mov ebp, edx
004ae78b push ebp
004ae78c push edi
004ae78d push ebx
004ae78e call 0x48a380
004ae793 test al, al
004ae795 jne 0x4ae8f9
004ae79b push 2
004ae79d push ebp
004ae79e push edi
004ae79f push ebx
004ae7a0 mov ecx, esi
004ae7a2 call 0x48a470
004ae7a7 test al, al
004ae7a9 jne 0x4ae8f9
004ae7af push ebp
004ae7b0 push edi
004ae7b1 push ebx
004ae7b2 mov ecx, esi
004ae7b4 call 0x48a560
004ae7b9 test al, al
004ae7bb jne 0x4ae8f9
004ae7c1 mov ebx, dword ptr [esp + 0x14]
004ae7c5 cmp word ptr [esi + 0x84c], 0
004ae7cd jne 0x4ae8f9
004ae7d3 test ebx, ebx
004ae7d5 je 0x4ae8f9
004ae7db cmp word ptr [esi + 0x524], 0
004ae7e3 jne 0x4b02a5
004ae7e9 mov ecx, esi
004ae7eb call 0x463530
004ae7f0 test al, al
004ae7f2 mov eax, dword ptr [esi + 0x770]
004ae7f8 je 0x4af781
004ae7fe test eax, eax
004ae800 jbe 0x4ae807
004ae802 cmp eax, 3
004ae805 jb 0x4ae814
004ae807 cmp dword ptr [esi + 0x790], 0
004ae80e jbe 0x4aecfb
004ae814 push 0
004ae816 mov ecx, esi
004ae818 call 0x468e80
004ae81d test al, al
004ae81f je 0x4aecfb
004ae825 cmp byte ptr [esi + 0x836], 0
004ae82c jne 0x4aecfb
004ae832 mov ebx, dword ptr [esp + 0x10]
004ae836 movsx ebp, bx
004ae839 push ebp
004ae83a mov ecx, esi
004ae83c call 0x48a700
004ae841 test al, al
004ae843 jne 0x4ae8f9
004ae849 lea edi, [esi + 0x5e8]
004ae84f push 0
004ae851 mov ecx, edi
004ae853 call 0x456c80
004ae858 cmp word ptr [eax], 0x64
004ae85c jl 0x4aeb93
004ae862 push 0
004ae864 mov ecx, edi
004ae866 call 0x456c80
004ae86b cmp word ptr [eax], 0xc7
004ae870 jg 0x4aeb93
004ae876 cmp bx, 0x32
004ae87a jg 0x4aeb93
004ae880 movzx ecx, word ptr [esi + 0x13c]
004ae887 cmp cx, 0x12b
004ae88c jle 0x4ae89d
004ae88e mov eax, dword ptr [esi + 0x190]
004ae894 cmp eax, 3
004ae897 je 0x4ae89d
004ae899 test eax, eax
004ae89b jne 0x4ae8a8
004ae89d cmp cx, 0x12c
004ae8a2 jge 0x4aeb93
004ae8a8 push 0
004ae8aa mov ecx, edi
004ae8ac call 0x456c80
004ae8b1 movsx eax, word ptr [eax]
004ae8b4 add eax, -0x64
004ae8b7 cmp eax, 0xb
004ae8ba ja 0x4aeb93
004ae8c0 jmp dword ptr [eax*4 + 0x4b0d74]
004ae8c7 cmp byte ptr [esi + 0x800], 0
004ae8ce jne 0x4ae8de
004ae8d0 add dword ptr [esi + 0x4c8], 1
004ae8d7 mov byte ptr [esi + 0x800], 1
004ae8de mov ecx, esi
004ae8e0 call 0x483ce0
004ae8e5 mov ecx, esi
004ae8e7 call 0x489660
004ae8ec push ebp
004ae8ed push 0x1f4
004ae8f2 mov ecx, esi
004ae8f4 call 0x487ba0
004ae8f9 pop ebp
004ae8fa pop edi
004ae8fb pop esi
004ae8fc pop ebx
004ae8fd add esp, 8

RANGE 00497a40 00497b30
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