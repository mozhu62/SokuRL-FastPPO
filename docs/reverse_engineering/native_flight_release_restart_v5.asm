; 本次仅只读检查现有 EXE，不运行功能测试，不修改训练合同。
; SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e

; 66 前空冲检查 movementCombination 位 1，setAction(202)
0048A380 push       esi
0048A381 mov        esi, ecx
0048A383 movsx      eax, byte ptr [esi + 0x49b]
0048A38A cmp        eax, dword ptr [esp + 0x10]
0048A38E jge        0x48a464
0048A394 cmp        word ptr [esi + 0x13c], 0xca
0048A39D jne        0x48a3b0
0048A39F movsx      ecx, word ptr [esi + 0x13e]
0048A3A6 cmp        ecx, dword ptr [esp + 0x14]
0048A3AA jl         0x48a464
0048A3B0 mov        eax, dword ptr [esi + 0x7c4]
0048A3B6 test       al, 1
0048A3B8 je         0x48a3c3
0048A3BA cmp        byte ptr [esi + 0x104], 1
0048A3C1 je         0x48a3d8
0048A3C3 test       al, 2
0048A3C5 je         0x48a464
0048A3CB cmp        byte ptr [esi + 0x104], 0xff
0048A3D2 jne        0x48a464
0048A3D8 push       0xca
0048A3DD mov        ecx, esi
0048A3DF call       0x489610
0048A3E4 movsx      edx, ax
0048A3E7 cmp        dword ptr [esp + 8], edx
0048A3EB jle        0x48a3f4
0048A3ED cmp        dword ptr [esp + 0xc], 0
0048A3F2 je         0x48a464
0048A3F4 fldz       
0048A3F6 fcom       dword ptr [esi + 0xf8]
0048A3FC fnstsw     ax
0048A3FE test       ah, 1
0048A401 je         0x48a416
0048A403 fld        dword ptr [esi + 0xf0]
0048A409 fcomp      qword ptr [0x857b20]
0048A40F fnstsw     ax
0048A411 test       ah, 0x41
0048A414 jne        0x48a462
0048A416 movzx      ecx, word ptr [esi + 0x13c]
0048A41D cmp        cx, 0x12b
0048A422 jle        0x48a433
0048A424 mov        eax, dword ptr [esi + 0x190]
0048A42A test       eax, eax
0048A42C je         0x48a433
0048A42E cmp        eax, 3
0048A431 jne        0x48a43a
0048A433 cmp        cx, 0x12c
0048A438 jge        0x48a462
0048A43A mov        ecx, esi
0048A43C fstp       dword ptr [esi + 0x12c]
0048A442 call       0x46d950
0048A447 mov        eax, dword ptr [esi]
0048A449 mov        edx, dword ptr [eax + 8]
0048A44C add        byte ptr [esi + 0x49b], 1
0048A453 push       0xca
0048A458 mov        ecx, esi
0048A45A call       edx
0048A45C mov        al, 1
0048A45E pop        esi
0048A45F ret        0x10
0048A462 fstp       st(0)
0048A464 xor        al, al
0048A466 pop        esi

; 44 后空冲检查 movementCombination 位 2，setAction(203)
0048A470 push       esi
0048A471 mov        esi, ecx
0048A473 movsx      eax, byte ptr [esi + 0x49b]
0048A47A cmp        eax, dword ptr [esp + 0x10]
0048A47E jge        0x48a554
0048A484 cmp        word ptr [esi + 0x13c], 0xcb
0048A48D jne        0x48a4a0
0048A48F movsx      ecx, word ptr [esi + 0x13e]
0048A496 cmp        ecx, dword ptr [esp + 0x14]
0048A49A jl         0x48a554
0048A4A0 mov        eax, dword ptr [esi + 0x7c4]
0048A4A6 test       al, 2
0048A4A8 je         0x48a4b3
0048A4AA cmp        byte ptr [esi + 0x104], 1
0048A4B1 je         0x48a4c8
0048A4B3 test       al, 1
0048A4B5 je         0x48a554
0048A4BB cmp        byte ptr [esi + 0x104], 0xff
0048A4C2 jne        0x48a554
0048A4C8 push       0xcb
0048A4CD mov        ecx, esi
0048A4CF call       0x489610
0048A4D4 movsx      edx, ax
0048A4D7 cmp        dword ptr [esp + 8], edx
0048A4DB jle        0x48a4e4
0048A4DD cmp        dword ptr [esp + 0xc], 0
0048A4E2 je         0x48a554
0048A4E4 fldz       
0048A4E6 fcom       dword ptr [esi + 0xf8]
0048A4EC fnstsw     ax
0048A4EE test       ah, 1
0048A4F1 je         0x48a506
0048A4F3 fld        dword ptr [esi + 0xf0]
0048A4F9 fcomp      qword ptr [0x857b20]
0048A4FF fnstsw     ax
0048A501 test       ah, 0x41
0048A504 jne        0x48a552
0048A506 movzx      ecx, word ptr [esi + 0x13c]
0048A50D cmp        cx, 0x12b
0048A512 jle        0x48a523
0048A514 mov        eax, dword ptr [esi + 0x190]
0048A51A test       eax, eax
0048A51C je         0x48a523
0048A51E cmp        eax, 3
0048A521 jne        0x48a52a
0048A523 cmp        cx, 0x12c
0048A528 jge        0x48a552
0048A52A mov        ecx, esi
0048A52C fstp       dword ptr [esi + 0x12c]
0048A532 call       0x46d950
0048A537 mov        eax, dword ptr [esi]
0048A539 mov        edx, dword ptr [eax + 8]
0048A53C add        byte ptr [esi + 0x49b], 1
0048A543 push       0xcb
0048A548 mov        ecx, esi
0048A54A call       edx
0048A54C mov        al, 1
0048A54E pop        esi
0048A54F ret        0x10
0048A552 fstp       st(0)
0048A554 xor        al, al
0048A556 pop        esi

; 方向加 D 飞翔 setAction(214)
0048A560 push       esi
0048A561 mov        esi, ecx
0048A563 movsx      eax, byte ptr [esi + 0x49b]
0048A56A cmp        eax, dword ptr [esp + 0x10]
0048A56E jge        0x48a6eb
0048A574 cmp        dword ptr [esi + 0x768], 1
0048A57B jb         0x48a6eb
0048A581 cmp        dword ptr [esi + 0x754], 0
0048A588 jne        0x48a597
0048A58A cmp        dword ptr [esi + 0x758], 0
0048A591 je         0x48a6eb
0048A597 fldz       
0048A599 fcomp      dword ptr [esi + 0xf8]
0048A59F fnstsw     ax
0048A5A1 test       ah, 1
0048A5A4 je         0x48a5bd
0048A5A6 fld        dword ptr [esi + 0xf0]
0048A5AC fcomp      qword ptr [0x857b20]
0048A5B2 fnstsw     ax
0048A5B4 test       ah, 0x41
0048A5B7 jne        0x48a6eb
0048A5BD push       0xd6
0048A5C2 call       0x489610
0048A5C7 movsx      ecx, ax
0048A5CA cmp        dword ptr [esp + 8], ecx
0048A5CE jle        0x48a5db
0048A5D0 cmp        dword ptr [esp + 0xc], 0
0048A5D5 je         0x48a6eb
0048A5DB movzx      ecx, word ptr [esi + 0x13c]
0048A5E2 cmp        cx, 0x12b
0048A5E7 jle        0x48a5f8
0048A5E9 mov        eax, dword ptr [esi + 0x190]
0048A5EF test       eax, eax
0048A5F1 je         0x48a5f8
0048A5F3 cmp        eax, 3
0048A5F6 jne        0x48a603
0048A5F8 cmp        cx, 0x12c
0048A5FD jge        0x48a6eb
0048A603 mov        ecx, dword ptr [esi + 0x758]
0048A609 test       ecx, ecx
0048A60B jle        0x48a64b
0048A60D movsx      eax, byte ptr [esi + 0x104]
0048A614 imul       eax, dword ptr [esi + 0x754]
0048A61B test       eax, eax
0048A61D jle        0x48a62b
0048A61F fld        dword ptr [0x85b998]
0048A625 fstp       dword ptr [esi + 0x7e0]
0048A62B jge        0x48a639
0048A62D fld        dword ptr [0x85b994]
0048A633 fstp       dword ptr [esi + 0x7e0]
0048A639 test       eax, eax
0048A63B jne        0x48a649
0048A63D fld        dword ptr [0x85b990]
0048A643 fstp       dword ptr [esi + 0x7e0]
0048A649 test       ecx, ecx
0048A64B jge        0x48a689
0048A64D movsx      eax, byte ptr [esi + 0x104]
0048A654 imul       eax, dword ptr [esi + 0x754]
0048A65B test       eax, eax
0048A65D jle        0x48a66b
0048A65F fld        dword ptr [0x85b98c]
0048A665 fstp       dword ptr [esi + 0x7e0]
0048A66B jge        0x48a679
0048A66D fld        dword ptr [0x85b988]
0048A673 fstp       dword ptr [esi + 0x7e0]
0048A679 test       eax, eax
0048A67B jne        0x48a689
0048A67D fld        dword ptr [0x85b984]
0048A683 fstp       dword ptr [esi + 0x7e0]
0048A689 test       ecx, ecx
0048A68B jne        0x48a6c1
0048A68D movsx      eax, byte ptr [esi + 0x104]
0048A694 imul       eax, dword ptr [esi + 0x754]
0048A69B test       eax, eax
0048A69D jle        0x48a6a7
0048A69F fldz       
0048A6A1 fstp       dword ptr [esi + 0x7e0]
0048A6A7 jge        0x48a6b5
0048A6A9 fld        dword ptr [0x87153c]
0048A6AF fstp       dword ptr [esi + 0x7e0]
0048A6B5 test       eax, eax
0048A6B7 jne        0x48a6c1
0048A6B9 fldz       
0048A6BB fstp       dword ptr [esi + 0x7e0]
0048A6C1 fldz       
0048A6C3 mov        ecx, esi
0048A6C5 fstp       dword ptr [esi + 0x12c]
0048A6CB call       0x46d950
0048A6D0 mov        edx, dword ptr [esi]
0048A6D2 mov        eax, dword ptr [edx + 8]
0048A6D5 add        byte ptr [esi + 0x49b], 1
0048A6DC push       0xd6
0048A6E1 mov        ecx, esi
0048A6E3 call       eax
0048A6E5 mov        al, 1
0048A6E7 pop        esi
0048A6E8 ret        0xc
0048A6EB xor        al, al
0048A6ED pop        esi

; 飞翔结束检查 D、计数与灵力
00493953 mov        eax, dword ptr [esi + 0x768]
00493959 test       eax, eax
0049395B jne        0x493967
0049395D cmp        word ptr [esi + 0x7d6], 0xa
00493965 jg         0x493975
00493967 cmp        word ptr [esi + 0x49e], 0
0049396F jg         0x493b03
00493975 test       eax, eax
00493977 jne        0x493983
00493979 cmp        word ptr [esi + 0x7d6], 0xa
00493981 jg         0x493991
00493983 cmp        word ptr [esi + 0x49e], 0
0049398B jg         0x493b03
