; 游戏可执行文件静态反汇编，供核对动作恢复与输入处理顺序。
RANGE 0049517c 00495474
0049517c movzx eax, word ptr [esi + 0x13e]
00495183 fstp st(0)
00495185 test ax, ax
00495188 je 0x49519b
0049518a cmp ax, 2
0049518e je 0x49519b
00495190 cmp ax, 5
00495194 je 0x49519b
00495196 cmp ax, cx
00495199 jne 0x4951a7
0049519b mov ecx, esi
0049519d call 0x487ca0
004951a2 mov edx, 1
004951a7 cmp dword ptr [esi + 0x75c], 0
004951ae jne 0x4951b7
004951b0 mov byte ptr [esi + 0x7f4], 0
004951b7 cmp word ptr [esi + 0x13e], dx
004951be jne 0x495203
004951c0 fld dword ptr [esi + 0xf8]
004951c6 mov ecx, esi
004951c8 fsub dword ptr [esi + 0x100]
004951ce fstp dword ptr [esi + 0xf8]
004951d4 call 0x487ea0
004951d9 test al, al
004951db je 0x495203
004951dd fldz 
004951df mov ecx, esi
004951e1 fst dword ptr [esi + 0xf8]
004951e7 fstp dword ptr [esi + 0x100]
004951ed call 0x4397f0
004951f2 fstp dword ptr [esi + 0xf0]
004951f8 mov eax, dword ptr [esi]
004951fa mov edx, dword ptr [eax + 0xc]
004951fd push 2
004951ff mov ecx, esi
00495201 call edx
00495203 cmp word ptr [esi + 0x13e], 2
0049520b jne 0x49523e
0049520d fld dword ptr [esi + 0xf4]
00495213 fsub qword ptr [0x8581b8]
00495219 fstp dword ptr [esp + 0x2c]
0049521d fld dword ptr [esp + 0x2c]
00495221 fst dword ptr [esi + 0xf4]
00495227 fldz 
00495229 fcom st(1)
0049522b fnstsw ax
0049522d fstp st(1)
0049522f test ah, 0x41
00495232 jne 0x49523c
00495234 fstp dword ptr [esi + 0xf4]
0049523a jmp 0x49523e
0049523c fstp st(0)
0049523e mov edi, 4
00495243 cmp word ptr [esi + 0x13e], di
0049524a jne 0x495292
0049524c fld dword ptr [esi + 0xf8]
00495252 mov ecx, esi
00495254 fsub dword ptr [esi + 0x100]
0049525a fstp dword ptr [esi + 0xf8]
00495260 call 0x487ea0
00495265 test al, al
00495267 je 0x495292
00495269 fldz 
0049526b mov ecx, esi
0049526d fstp dword ptr [esi + 0xf8]
00495273 call 0x4397f0
00495278 fstp dword ptr [esi + 0xf0]
0049527e mov eax, dword ptr [esi]
00495280 mov edx, dword ptr [eax + 0xc]
00495283 push 5
00495285 mov ecx, esi
00495287 call edx
00495289 push 0x1d
0049528b mov ecx, esi
0049528d call 0x439490
00495292 movzx eax, word ptr [esi + 0x13e]
00495299 cmp ax, 5
0049529d jne 0x4952ac
0049529f cmp dword ptr [esi + 0x144], 0xc
004952a6 jge 0x49d671
004952ac cmp ax, 6
004952b0 jne 0x4952ea
004952b2 fld dword ptr [esi + 0xf4]
004952b8 fsub qword ptr [0x8677c8]
004952be fstp dword ptr [esp + 0x30]
004952c2 fld dword ptr [esp + 0x30]
004952c6 fst dword ptr [esi + 0xf4]
004952cc fldz 
004952ce fcom st(1)
004952d0 fnstsw ax
004952d2 fstp st(1)
004952d4 test ah, 0x41
004952d7 jne 0x4952e8
004952d9 fstp dword ptr [esi + 0xf4]
004952df mov byte ptr [esi + 0x49a], 0
004952e6 jmp 0x4952ea
004952e8 fstp st(0)
004952ea fld dword ptr [esi + 0xf4]
004952f0 fcomp qword ptr [0x858eb0]
004952f6 fnstsw ax
004952f8 test ah, 0x41
004952fb jne 0x49530f
004952fd fld dword ptr [esi + 0xf4]
00495303 fsub qword ptr [0x8677a0]
00495309 fstp dword ptr [esi + 0xf4]
0049530f mov ecx, esi
00495311 call 0x438c60
00495316 test al, al
00495318 je 0x495325
0049531a mov eax, dword ptr [esi]
0049531c mov edx, dword ptr [eax + 8]
0049531f push 0
00495321 mov ecx, esi
00495323 call edx
00495325 cmp dword ptr [esi + 0x144], 0
0049532c jne 0x4953ef
00495332 cmp word ptr [esi + 0x142], 0
0049533a jne 0x4953ef
00495340 cmp word ptr [esi + 0x140], 0
00495348 jne 0x4953ef
0049534e cmp word ptr [esi + 0x13e], 1
00495356 jne 0x4953ef
0049535c cmp byte ptr [esi + 0x7f4], 1
00495363 mov ecx, esi
00495365 jne 0x4953bd
00495367 mov eax, dword ptr [esi]
00495369 mov edx, dword ptr [eax + 0xc]
0049536c push 3
0049536e call edx
00495370 fld dword ptr [esi + 0xf0]
00495376 fadd qword ptr [0x857990]
0049537c movzx eax, byte ptr [esi + 0x104]
00495383 push 1
00495385 push eax
00495386 fstp dword ptr [esp + 0x1c]
0049538a sub esp, 8
0049538d fld dword ptr [esp + 0x24]
00495391 mov ecx, esi
00495393 fstp dword ptr [esp + 4]
00495397 fld dword ptr [esi + 0xec]
0049539d fadd qword ptr [0x8677b0]
004953a3 fstp dword ptr [esp + 0x24]
004953a7 fld dword ptr [esp + 0x24]
004953ab fstp dword ptr [esp]
004953ae push 0x3e
004953b0 call 0x438ce0
004953b5 pop edi
004953b6 pop esi
004953b7 pop ebp
004953b8 pop ebx
004953b9 mov esp, ebp
004953bb pop ebp
004953bc ret 
004953bd push 0x1c
004953bf mov byte ptr [esi + 0x49a], 0
004953c6 call 0x439490
004953cb fld dword ptr [0x86782c]
004953d1 fstp dword ptr [esi + 0xf4]
004953d7 fld dword ptr [0x858830]
004953dd fstp dword ptr [esi + 0xf8]
004953e3 fld dword ptr [0x85b9c0]
004953e9 fstp dword ptr [esi + 0x100]
004953ef mov eax, dword ptr [esi + 0x144]
004953f5 test eax, eax
004953f7 jne 0x4a3dcc
004953fd cmp word ptr [esi + 0x142], ax
00495404 jne 0x49541d
00495406 cmp word ptr [esi + 0x140], ax
0049540d jne 0x49541d
0049540f cmp word ptr [esi + 0x13e], 3
00495417 je 0x490e58
0049541d test eax, eax
0049541f jne 0x4a3dcc
00495425 cmp word ptr [esi + 0x142], ax
0049542c jne 0x4a3dcc
00495432 cmp word ptr [esi + 0x140], ax
00495439 jne 0x4a3dcc
0049543f cmp word ptr [esi + 0x13e], di
00495446 jne 0x4a3dcc
0049544c fld dword ptr [0x85ba68]
00495452 fstp dword ptr [esi + 0xf4]
00495458 fld dword ptr [0x85b870]
0049545e fstp dword ptr [esi + 0xf8]
00495464 fld1 
00495466 fstp dword ptr [esi + 0x100]
0049546c pop edi
0049546d pop esi
0049546e pop ebp
0049546f pop ebx
00495470 mov esp, ebp
00495472 pop ebp
00495473 ret 
RANGE 004b0390 004b0829
004b0391 call 0x463530
004b0396 test al, al
004b0398 je 0x4b06ca
004b039e mov edi, 0xc8
004b03a3 cmp word ptr [esi + 0x13c], di
004b03aa jne 0x4b040b
004b03ac cmp dword ptr [esi + 0x758], 0
004b03b3 jne 0x4b040b
004b03b5 movsx eax, byte ptr [esi + 0x104]
004b03bc mov edx, dword ptr [esi + 0x754]
004b03c2 imul edx, eax
004b03c5 test edx, edx
004b03c7 jg 0x4b03d6
004b03c9 mov ecx, dword ptr [esi + 0x774]
004b03cf imul ecx, eax
004b03d2 test ecx, ecx
004b03d4 jle 0x4b040b
004b03d6 push 0x131
004b03db mov ecx, esi
004b03dd call 0x489610
004b03e2 cmp bx, ax
004b03e5 jg 0x4b040b
004b03e7 fldz 
004b03e9 mov edx, dword ptr [esi]
004b03eb fstp dword ptr [esi + 0x12c]
004b03f1 push 0x131
004b03f6 mov eax, dword ptr [edx + 8]
004b03f9 mov ecx, esi
004b03fb call eax
004b03fd pop ebp
004b03fe pop edi
004b03ff mov ecx, esi
004b0401 pop esi
004b0402 pop ebx
004b0403 add esp, 8
004b0406 jmp 0x46cac0
004b040b movzx ecx, word ptr [esi + 0x13c]
004b0412 cmp cx, 0x12b
004b0417 jle 0x4b0428
004b0419 mov eax, dword ptr [esi + 0x190]
004b041f test eax, eax
004b0421 je 0x4b0428
004b0423 cmp eax, 3
004b0426 jne 0x4b0433
004b0428 cmp cx, 0x12c
004b042d jge 0x4b051e
004b0433 cmp dword ptr [esi + 0x758], 0
004b043a jg 0x4b0445
004b043c cmp dword ptr [esi + 0x778], 0
004b0443 jle 0x4b049b
004b0445 movsx eax, byte ptr [esi + 0x104]
004b044c mov ecx, dword ptr [esi + 0x754]
004b0452 imul ecx, eax
004b0455 test ecx, ecx
004b0457 jg 0x4b0466
004b0459 mov edx, dword ptr [esi + 0x774]
004b045f imul edx, eax
004b0462 test edx, edx
004b0464 jle 0x4b049b
004b0466 push 0x130
004b046b mov ecx, esi
004b046d call 0x489610
004b0472 cmp bx, ax
004b0475 jg 0x4b049b
004b0477 fldz 
004b0479 mov eax, dword ptr [esi]
004b047b fstp dword ptr [esi + 0x12c]
004b0481 push 0x130
004b0486 mov edx, dword ptr [eax + 8]
004b0489 mov ecx, esi
004b048b call edx
004b048d pop ebp
004b048e pop edi
004b048f mov ecx, esi
004b0491 pop esi
004b0492 pop ebx
004b0493 add esp, 8
004b0496 jmp 0x46cac0
004b049b cmp dword ptr [esi + 0x758], 0
004b04a2 jg 0x4b04ad
004b04a4 cmp dword ptr [esi + 0x778], 0
004b04ab jle 0x4b04cf
004b04ad push 0x12f
004b04b2 mov ecx, esi
004b04b4 call 0x489610
004b04b9 cmp bx, ax
004b04bc jg 0x4b04cf
004b04be fldz 
004b04c0 mov eax, dword ptr [esi]
004b04c2 fstp dword ptr [esi + 0x12c]
004b04c8 push 0x12f
004b04cd jmp 0x4b0486
004b04cf cmp dword ptr [esi + 0x758], 0
004b04d6 jne 0x4b051e
004b04d8 movsx eax, byte ptr [esi + 0x104]
004b04df mov ecx, dword ptr [esi + 0x754]
004b04e5 imul ecx, eax
004b04e8 test ecx, ecx
004b04ea jg 0x4b04f9
004b04ec mov edx, dword ptr [esi + 0x774]
004b04f2 imul edx, eax
004b04f5 test edx, edx
004b04f7 jle 0x4b051e
004b04f9 push 0x12e
004b04fe mov ecx, esi
004b0500 call 0x489610
004b0505 cmp bx, ax
004b0508 jg 0x4b051e
004b050a fldz 
004b050c mov eax, dword ptr [esi]
004b050e fstp dword ptr [esi + 0x12c]
004b0514 push 0x12e
004b0519 jmp 0x4b0486
004b051e movzx eax, word ptr [esi + 0x13c]
004b0525 cmp ax, 0x12b
004b0529 jle 0x4b053a
004b052b mov ecx, dword ptr [esi + 0x190]
004b0531 test ecx, ecx
004b0533 je 0x4b053a
004b0535 cmp ecx, 3
004b0538 jne 0x4b0540
004b053a cmp ax, 0x12c
004b053e jge 0x4b059c
004b0540 cmp dword ptr [esi + 0x758], 0
004b0547 jl 0x4b059c
004b0549 movsx ecx, byte ptr [esi + 0x104]
004b0550 mov edx, dword ptr [esi + 0x754]
004b0556 imul edx, ecx
004b0559 test edx, edx
004b055b jl 0x4b056a
004b055d mov edx, dword ptr [esi + 0x774]
004b0563 imul edx, ecx
004b0566 test edx, edx
004b0568 jge 0x4b059c
004b056a push 0x14a
004b056f mov ecx, esi
004b0571 call 0x489610
004b0576 cmp bx, ax
004b0579 jle 0x4b0588
004b057b movzx eax, word ptr [esi + 0x13c]
004b0582 cmp ax, 0x14a
004b0586 jne 0x4b059c
004b0588 fldz 
004b058a mov eax, dword ptr [esi]
004b058c fstp dword ptr [esi + 0x12c]
004b0592 push 0x14a
004b0597 jmp 0x4b0486
004b059c cmp ax, 0x12b
004b05a0 jle 0x4b05ff
004b05a2 mov ecx, dword ptr [esi + 0x190]
004b05a8 test ecx, ecx
004b05aa je 0x4b05ff
004b05ac cmp ecx, 3
004b05af je 0x4b05ff
004b05b1 cmp ax, 0x141
004b05b5 jne 0x4b05cb
004b05b7 fldz 
004b05b9 mov eax, dword ptr [esi]
004b05bb fstp dword ptr [esi + 0x12c]
004b05c1 push 0x142
004b05c6 jmp 0x4b0486
004b05cb cmp ax, 0x140
004b05cf jne 0x4b05e5
004b05d1 fldz 
004b05d3 mov eax, dword ptr [esi]
004b05d5 fstp dword ptr [esi + 0x12c]
004b05db push 0x141
004b05e0 jmp 0x4b0486
004b05e5 cmp ax, 0x12c
004b05e9 jne 0x4b05ff
004b05eb fldz 
004b05ed mov eax, dword ptr [esi]
004b05ef fstp dword ptr [esi + 0x12c]
004b05f5 push 0x140
004b05fa jmp 0x4b0486
004b05ff mov eax, dword ptr [esi + 0x170]
004b0605 fld dword ptr [esi + 0xec]
004b060b fsub dword ptr [eax + 0xec]
004b0611 fstp dword ptr [esp + 0x14]
004b0615 fld dword ptr [esp + 0x14]
004b0619 fabs 
004b061b fstp dword ptr [esp + 0x14]
004b061f fld dword ptr [esp + 0x14]
004b0623 fcomp qword ptr [0x85b900]
004b0629 fnstsw ax
004b062b test ah, 0x41
004b062e jne 0x4b0679
004b0630 push 0x12d
004b0635 mov ecx, esi
004b0637 call 0x489610
004b063c cmp bx, ax
004b063f jg 0x4b0679
004b0641 movzx ecx, word ptr [esi + 0x13c]
004b0648 cmp cx, 0x12b
004b064d jle 0x4b065e
004b064f mov eax, dword ptr [esi + 0x190]
004b0655 test eax, eax
004b0657 je 0x4b065e
004b0659 cmp eax, 3
004b065c jne 0x4b0665
004b065e cmp cx, 0x12c
004b0663 jge 0x4b0679
004b0665 fldz 
004b0667 mov edx, dword ptr [esi]
004b0669 fstp dword ptr [esi + 0x12c]
004b066f push 0x12d
004b0674 jmp 0x4b03f6
004b0679 push 0x12c
004b067e mov ecx, esi
004b0680 call 0x489610
004b0685 cmp bx, ax
004b0688 jg 0x4b02df
004b068e movzx ecx, word ptr [esi + 0x13c]
004b0695 cmp cx, 0x12b
004b069a jle 0x4b06ab
004b069c mov eax, dword ptr [esi + 0x190]
004b06a2 test eax, eax
004b06a4 je 0x4b06ab
004b06a6 cmp eax, 3
004b06a9 jne 0x4b06b6
004b06ab cmp cx, 0x12c
004b06b0 jge 0x4b02df
004b06b6 fldz 
004b06b8 mov edx, dword ptr [esi]
004b06ba fstp dword ptr [esi + 0x12c]
004b06c0 push 0x12c
004b06c5 jmp 0x4b03f6
004b06ca movzx ecx, word ptr [esi + 0x13c]
004b06d1 cmp cx, 0x12b
004b06d6 jle 0x4b06e7
004b06d8 mov eax, dword ptr [esi + 0x190]
004b06de test eax, eax
004b06e0 je 0x4b06e7
004b06e2 cmp eax, 3
004b06e5 jne 0x4b06f2
004b06e7 cmp cx, 0x12c
004b06ec jge 0x4b02da
004b06f2 cmp dword ptr [esi + 0x758], 0
004b06f9 jl 0x4b0704
004b06fb cmp dword ptr [esi + 0x778], 0
004b0702 jge 0x4b0732
004b0704 cmp dword ptr [esi + 0x754], 0
004b070b jne 0x4b0732
004b070d push 0x135
004b0712 mov ecx, esi
004b0714 call 0x489610
004b0719 cmp bx, ax
004b071c jg 0x4b0732
004b071e fldz 
004b0720 mov edx, dword ptr [esi]
004b0722 fstp dword ptr [esi + 0x12c]
004b0728 push 0x135
004b072d jmp 0x4b03f6
004b0732 cmp dword ptr [esi + 0x758], 0
004b0739 jg 0x4b0744
004b073b cmp dword ptr [esi + 0x778], 0
004b0742 jle 0x4b0769
004b0744 push 0x134
004b0749 mov ecx, esi
004b074b call 0x489610
004b0750 cmp bx, ax
004b0753 jg 0x4b0769
004b0755 fldz 
004b0757 mov edx, dword ptr [esi]
004b0759 fstp dword ptr [esi + 0x12c]
004b075f push 0x134
004b0764 jmp 0x4b03f6
004b0769 cmp dword ptr [esi + 0x758], 0
004b0770 jne 0x4b07c8
004b0772 movsx eax, byte ptr [esi + 0x104]
004b0779 mov ecx, dword ptr [esi + 0x754]
004b077f imul ecx, eax
004b0782 test ecx, ecx
004b0784 jg 0x4b0793
004b0786 mov edx, dword ptr [esi + 0x774]
004b078c imul edx, eax
004b078f test edx, edx
004b0791 jle 0x4b07c8
004b0793 push 0x133
004b0798 mov ecx, esi
004b079a call 0x489610
004b079f cmp bx, ax
004b07a2 jg 0x4b07c8
004b07a4 mov eax, dword ptr [esi]
004b07a6 fldz 
004b07a8 mov edx, dword ptr [eax + 8]
004b07ab fstp dword ptr [esi + 0x12c]
004b07b1 push 0x133
004b07b6 mov ecx, esi
004b07b8 call edx
004b07ba pop ebp
004b07bb pop edi
004b07bc mov ecx, esi
004b07be pop esi
004b07bf pop ebx
004b07c0 add esp, 8
004b07c3 jmp 0x46cac0
004b07c8 push 0x132
004b07cd mov ecx, esi
004b07cf call 0x489610
004b07d4 cmp bx, ax
004b07d7 jg 0x4b02da
004b07dd movzx ecx, word ptr [esi + 0x13c]
004b07e4 cmp cx, 0x12b
004b07e9 jle 0x4b07fa
004b07eb mov eax, dword ptr [esi + 0x190]
004b07f1 test eax, eax
004b07f3 je 0x4b07fa
004b07f5 cmp eax, 3
004b07f8 jne 0x4b0805
004b07fa cmp cx, 0x12c
004b07ff jge 0x4b02da
004b0805 mov eax, dword ptr [esi]
004b0807 fldz 
004b0809 mov edx, dword ptr [eax + 8]
004b080c fstp dword ptr [esi + 0x12c]
004b0812 push 0x132
004b0817 mov ecx, esi
004b0819 call edx
004b081b pop ebp
004b081c pop edi
004b081d mov ecx, esi
004b081f pop esi
004b0820 pop ebx
004b0821 add esp, 8
004b0824 jmp 0x46cac0
RANGE 00438c60 00438ca0
00438c60 mov eax, 1
00438c65 push esi
00438c66 mov esi, ecx
00438c68 add dword ptr [esi + 0x144], eax
00438c6e add word ptr [esi + 0x142], ax
00438c75 movzx eax, word ptr [esi + 0x142]
00438c7c cmp ax, word ptr [esi + 0x14c]
00438c83 jl 0x438c9a
00438c85 mov eax, dword ptr [esi]
00438c87 mov edx, dword ptr [eax + 0x20]
00438c8a call edx
00438c8c test al, al
00438c8e je 0x438c9a
00438c90 mov eax, dword ptr [esi]
00438c92 mov edx, dword ptr [eax + 0x14]
00438c95 mov ecx, esi
00438c97 pop esi
00438c98 jmp edx
00438c9a xor al, al
00438c9c pop esi
00438c9d ret 
00438c9e int3 
00438c9f int3 