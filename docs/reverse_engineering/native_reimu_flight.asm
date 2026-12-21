00493560 mov ecx, esi
00493562 call 0x438c60
00493567 test al, al
00493569 jne 0x497aeb
0049356f cmp dword ptr [esi + 0x144], 0
00493576 jne 0x4935a5
00493578 cmp word ptr [esi + 0x142], 0
00493580 jne 0x4935a5
00493582 cmp word ptr [esi + 0x140], 0
0049358a jne 0x4935a5
0049358c mov ebx, 1
00493591 cmp word ptr [esi + 0x13e], bx
00493598 jne 0x4935aa
0049359a push 0x1f
0049359c mov ecx, esi
0049359e call 0x439490
004935a3 jmp 0x4935aa
004935a5 mov ebx, 1
004935aa cmp dword ptr [esi + 0x144], 0
004935b1 jne 0x4935d5
004935b3 cmp word ptr [esi + 0x142], 0
004935bb jne 0x4935d5
004935bd cmp word ptr [esi + 0x140], 0
004935c5 jne 0x4935d5
004935c7 cmp word ptr [esi + 0x13e], 6
004935cf je 0x497aeb
004935d5 mov eax, dword ptr [esi + 0x758]
004935db movsx ecx, byte ptr [esi + 0x104]
004935e2 test eax, eax
004935e4 mov eax, dword ptr [esi + 0x754]
004935ea mov edi, 0xb4
004935ef jle 0x49361c
004935f1 imul eax, ecx
004935f4 test eax, eax
004935f6 jle 0x493603
004935f8 mov word ptr [esi + 0x7d2], 0xffd3
00493601 jmp 0x493664
00493603 xor edx, edx
00493605 test eax, eax
00493607 setge dl
0049360a sub edx, 1
0049360d and edx, 0xffffffd3
00493610 add edx, -0x5a
00493613 mov word ptr [esi + 0x7d2], dx
0049361a jmp 0x493664
0049361c jge 0x493649
0049361e imul eax, ecx
00493621 test eax, eax
00493623 jle 0x493630
00493625 mov word ptr [esi + 0x7d2], 0x2d
0049362e jmp 0x493664
00493630 xor edx, edx
00493632 test eax, eax
00493634 setge dl
00493637 sub edx, 1
0049363a and edx, 0x2d
0049363d add edx, 0x5a
00493640 mov word ptr [esi + 0x7d2], dx
00493647 jmp 0x493664
00493649 imul eax, ecx
0049364c test eax, eax
0049364e jle 0x49365b
00493650 mov word ptr [esi + 0x7d2], 0
00493659 jmp 0x493664
0049365b jge 0x493664
0049365d mov word ptr [esi + 0x7d2], di
00493664 movzx eax, word ptr [esi + 0x13e]
0049366b cmp ax, 5
0049366f je 0x493677
00493671 cmp ax, 6
00493675 jne 0x493689
00493677 fld dword ptr [esi + 0xf8]
0049367d fsub dword ptr [esi + 0x100]
00493683 fstp dword ptr [esi + 0xf8]
00493689 movzx eax, word ptr [esi + 0x13e]
00493690 test ax, ax
00493693 jle 0x493b03
00493699 cmp ax, 5
0049369d jge 0x493b03
004936a3 add word ptr [esi + 0x7d6], bx
004936aa fld dword ptr [esi + 0x7e0]
004936b0 call 0x820230
004936b5 movzx ecx, word ptr [esi + 0x7d2]
004936bc sub cx, ax
004936bf cmp cx, di
004936c2 mov word ptr [esi + 0x7d4], cx
004936c9 jle 0x4936d8
004936cb add ecx, 0xfffffe98
004936d1 mov word ptr [esi + 0x7d4], cx
004936d8 movzx eax, word ptr [esi + 0x7d4]
004936df cmp ax, 0xff4c
004936e3 jge 0x4936f1
004936e5 add eax, 0x168
004936ea mov word ptr [esi + 0x7d4], ax
004936f1 cmp word ptr [esi + 0x7d4], 0
004936f9 fld1 
004936fb fld qword ptr [0x857f80]
00493701 jle 0x493726
00493703 cmp dword ptr [esi + 0x52c], 0
0049370a fld dword ptr [esi + 0x7e0]
00493710 jne 0x493716
00493712 fadd st(1)
00493714 jmp 0x493718
00493716 fadd st(2)
00493718 fstp dword ptr [esi + 0x7e0]
0049371e cmp word ptr [esi + 0x7d4], 0
00493726 jge 0x493751
00493728 cmp dword ptr [esi + 0x52c], 0
0049372f jne 0x493741
00493731 fstp st(1)
00493733 fsubr dword ptr [esi + 0x7e0]
00493739 fstp dword ptr [esi + 0x7e0]
0049373f jmp 0x493755
00493741 fstp st(0)
00493743 fsubr dword ptr [esi + 0x7e0]
00493749 fstp dword ptr [esi + 0x7e0]
0049374f jmp 0x493755
00493751 fstp st(1)
00493753 fstp st(0)
00493755 fld dword ptr [esi + 0x7e0]
0049375b push ecx
0049375c fstp dword ptr [esp]
0049375f call 0x4095f0
00493764 fmul dword ptr [esi + 0x7dc]
0049376a fstp dword ptr [esi + 0xf4]
00493770 fld dword ptr [esi + 0x7e0]
00493776 fstp dword ptr [esp]
00493779 call 0x409580
0049377e fmul dword ptr [esi + 0x7dc]
00493784 add esp, 4
00493787 fstp dword ptr [esp + 0x14]
0049378b fld dword ptr [esp + 0x14]
0049378f fst dword ptr [esi + 0xf8]
00493795 fld dword ptr [0x85bc40]
0049379b fcomp dword ptr [esi + 0xf0]
004937a1 fnstsw ax
004937a3 test ah, 5
004937a6 jp 0x4937bd
004937a8 fldz 
004937aa fcom st(1)
004937ac fnstsw ax
004937ae fstp st(1)
004937b0 test ah, 5
004937b3 jp 0x4937bd
004937b5 fstp dword ptr [esi + 0xf8]
004937bb jmp 0x4937bf
004937bd fstp st(0)
004937bf fld dword ptr [esi + 0x7dc]
004937c5 fadd qword ptr [0x85a280]
004937cb fstp dword ptr [esp + 0x2c]
004937cf fld dword ptr [esp + 0x2c]
004937d3 fst dword ptr [esi + 0x7dc]
004937d9 fld dword ptr [0x86782c]
004937df fcom st(1)
004937e1 fnstsw ax
004937e3 fstp st(1)
004937e5 test ah, 5
004937e8 jp 0x4937f2
004937ea fstp dword ptr [esi + 0x7dc]
004937f0 jmp 0x4937f4
004937f2 fstp st(0)
004937f4 cmp dword ptr [esi + 0x52c], 0
004937fb push ebx
004937fc mov ecx, esi
004937fe jne 0x493804
00493800 push 5
00493802 jmp 0x493806
00493804 push 0xa
00493806 call 0x47a9e0
0049380b fld dword ptr [esi + 0x7e0]
00493811 fchs 
00493813 fstp dword ptr [esi + 0x12c]
00493819 fldz 
0049381b fcom dword ptr [esi + 0xf4]
00493821 fnstsw ax
00493823 test ah, 0x41
00493826 jne 0x49383a
00493828 fld dword ptr [esi + 0x7e0]
0049382e fsubr qword ptr [0x871510]
00493834 fstp dword ptr [esi + 0x12c]
0049383a fcom dword ptr [esi + 0xf4]
00493840 fnstsw ax
00493842 test ah, 0x41
00493845 jne 0x49385f
00493847 cmp word ptr [esi + 0x13e], bx
0049384e jne 0x49385f
00493850 mov edx, dword ptr [esi]
00493852 fstp st(0)
00493854 mov eax, dword ptr [edx + 0xc]
00493857 push 3
00493859 mov ecx, esi
0049385b call eax
0049385d fldz 
0049385f fcom dword ptr [esi + 0xf4]
00493865 fnstsw ax
00493867 test ah, 0x41
0049386a jp 0x493884
0049386c cmp word ptr [esi + 0x13e], 3
00493874 jne 0x493884
00493876 mov edx, dword ptr [esi]
00493878 fstp st(0)
0049387a mov eax, dword ptr [edx + 0xc]
0049387d push ebx
0049387e mov ecx, esi
00493880 call eax
00493882 fldz 
00493884 fcom dword ptr [esi + 0xf4]
0049388a fnstsw ax
0049388c test ah, 0x41
0049388f jne 0x4938aa
00493891 cmp word ptr [esi + 0x13e], 2
00493899 jne 0x4938aa
0049389b mov edx, dword ptr [esi]
0049389d fstp st(0)
0049389f mov eax, dword ptr [edx + 0xc]
004938a2 push 4
004938a4 mov ecx, esi
004938a6 call eax
004938a8 fldz 
004938aa fcomp dword ptr [esi + 0xf4]
004938b0 fnstsw ax
004938b2 test ah, 0x41
004938b5 jp 0x4938cc
004938b7 cmp word ptr [esi + 0x13e], 4
004938bf jne 0x4938cc
004938c1 mov edx, dword ptr [esi]
004938c3 mov eax, dword ptr [edx + 0xc]
004938c6 push 2
004938c8 mov ecx, esi
004938ca call eax
004938cc mov eax, dword ptr [esi + 0x144]
004938d2 cdq 
004938d3 mov ecx, 5
004938d8 idiv ecx
004938da cmp edx, ebx
004938dc jne 0x493953
004938de movzx edx, byte ptr [esi + 0x104]
004938e5 fld dword ptr [esi + 0x7e0]
004938eb push ebx
004938ec push edx
004938ed push ecx
004938ee fstp dword ptr [esp]
004938f1 call 0x409580
004938f6 fld qword ptr [0x857b20]
004938fc fmul st(1), st(0)
004938fe fld dword ptr [esi + 0xf0]
00493904 faddp st(2)
00493906 faddp st(1)
00493908 fstp dword ptr [esp + 0x20]
0049390c fld dword ptr [esp + 0x20]
00493910 fstp dword ptr [esp]
00493913 push ecx
00493914 fld dword ptr [esi + 0x7e0]
0049391a fstp dword ptr [esp]
0049391d call 0x4095f0
00493922 movsx eax, byte ptr [esi + 0x104]
00493929 fmul qword ptr [0x857b20]
0049392f mov dword ptr [esp + 0x24], eax
00493933 mov ecx, esi
00493935 fild dword ptr [esp + 0x24]
00493939 fmulp st(1)
0049393b fadd dword ptr [esi + 0xec]
00493941 fstp dword ptr [esp + 0x24]
00493945 fld dword ptr [esp + 0x24]
00493949 fstp dword ptr [esp]
0049394c push 0x7d
0049394e call 0x438ce0
00493953 mov eax, dword ptr [esi + 0x768]
00493959 test eax, eax
0049395b jne 0x493967
0049395d cmp word ptr [esi + 0x7d6], 0xa
00493965 jg 0x493975
00493967 cmp word ptr [esi + 0x49e], 0
0049396f jg 0x493b03
00493975 test eax, eax
00493977 jne 0x493983
00493979 cmp word ptr [esi + 0x7d6], 0xa
00493981 jg 0x493991
00493983 cmp word ptr [esi + 0x49e], 0
0049398b jg 0x493b03
00493991 lea ecx, [esi + 4]
00493994 call 0x438bb0
00493999 movzx eax, word ptr [esi + 0x13e]
004939a0 cmp ax, bx
004939a3 je 0x4939af
004939a5 cmp ax, 2
004939a9 jne 0x493a3c
004939af mov cl, byte ptr [esi + 0x104]
004939b5 fld dword ptr [esi + 0xec]
004939bb cmp cl, 1
004939be jne 0x493a02
004939c0 mov ecx, dword ptr [esi + 0x170]
004939c6 fld dword ptr [ecx + 0xec]
004939cc mov ecx, esi
004939ce fcompp 
004939d0 fnstsw ax
004939d2 test ah, 5
004939d5 jp 0x4939f7
004939d7 mov byte ptr [esi + 0x104], 0xff
004939de fld dword ptr [esi + 0xf4]
004939e4 mov edx, dword ptr [esi]
004939e6 fchs 
004939e8 mov eax, dword ptr [edx + 0xc]
004939eb fstp dword ptr [esi + 0xf4]
004939f1 push 6
004939f3 call eax
004939f5 jmp 0x493a3c
004939f7 mov edx, dword ptr [esi]
004939f9 mov eax, dword ptr [edx + 0xc]
004939fc push 5
004939fe call eax
00493a00 jmp 0x493a3c
00493a02 mov edx, dword ptr [esi + 0x170]
00493a08 fld dword ptr [edx + 0xec]
00493a0e fcompp 
00493a10 fnstsw ax
00493a12 test ah, 0x41
00493a15 jne 0x493a31
00493a17 neg cl
00493a19 mov byte ptr [esi + 0x104], cl
00493a1f fld dword ptr [esi + 0xf4]
00493a25 fchs 
00493a27 push 6
00493a29 fstp dword ptr [esi + 0xf4]
00493a2f jmp 0x493a33
00493a31 push 5
00493a33 mov eax, dword ptr [esi]
00493a35 mov edx, dword ptr [eax + 0xc]
00493a38 mov ecx, esi
00493a3a call edx
00493a3c movzx eax, word ptr [esi + 0x13e]
00493a43 cmp ax, 3
00493a47 je 0x493a53
00493a49 cmp ax, 4
00493a4d jne 0x4a3dcc
00493a53 mov cl, byte ptr [esi + 0x104]
00493a59 fld dword ptr [esi + 0xec]

00493953 mov eax, dword ptr [esi + 0x768]
00493959 test eax, eax
0049395b jne 0x493967
0049395d cmp word ptr [esi + 0x7d6], 0xa
00493965 jg 0x493975
00493967 cmp word ptr [esi + 0x49e], 0
0049396f jg 0x493b03
00493975 test eax, eax
00493977 jne 0x493983
00493979 cmp word ptr [esi + 0x7d6], 0xa
00493981 jg 0x493991
00493983 cmp word ptr [esi + 0x49e], 0
0049398b jg 0x493b03
00493991 lea ecx, [esi + 4]
00493994 call 0x438bb0
00493999 movzx eax, word ptr [esi + 0x13e]
004939a0 cmp ax, bx
004939a3 je 0x4939af
004939a5 cmp ax, 2
004939a9 jne 0x493a3c
004939af mov cl, byte ptr [esi + 0x104]
004939b5 fld dword ptr [esi + 0xec]
004939bb cmp cl, 1
004939be jne 0x493a02
004939c0 mov ecx, dword ptr [esi + 0x170]
004939c6 fld dword ptr [ecx + 0xec]
004939cc mov ecx, esi
004939ce fcompp 
004939d0 fnstsw ax
004939d2 test ah, 5
004939d5 jp 0x4939f7
004939d7 mov byte ptr [esi + 0x104], 0xff
004939de fld dword ptr [esi + 0xf4]
004939e4 mov edx, dword ptr [esi]
004939e6 fchs 
004939e8 mov eax, dword ptr [edx + 0xc]
004939eb fstp dword ptr [esi + 0xf4]
004939f1 push 6
004939f3 call eax
004939f5 jmp 0x493a3c
004939f7 mov edx, dword ptr [esi]
004939f9 mov eax, dword ptr [edx + 0xc]
004939fc push 5
004939fe call eax
00493a00 jmp 0x493a3c
00493a02 mov edx, dword ptr [esi + 0x170]
00493a08 fld dword ptr [edx + 0xec]
00493a0e fcompp 
00493a10 fnstsw ax
00493a12 test ah, 0x41
00493a15 jne 0x493a31
00493a17 neg cl
00493a19 mov byte ptr [esi + 0x104], cl
00493a1f fld dword ptr [esi + 0xf4]
00493a25 fchs 
00493a27 push 6
00493a29 fstp dword ptr [esi + 0xf4]
00493a2f jmp 0x493a33
00493a31 push 5
00493a33 mov eax, dword ptr [esi]
00493a35 mov edx, dword ptr [eax + 0xc]
00493a38 mov ecx, esi
00493a3a call edx
00493a3c movzx eax, word ptr [esi + 0x13e]
00493a43 cmp ax, 3
00493a47 je 0x493a53
00493a49 cmp ax, 4
00493a4d jne 0x4a3dcc
00493a53 mov cl, byte ptr [esi + 0x104]
00493a59 fld dword ptr [esi + 0xec]
00493a5f cmp cl, 1
00493a62 jne 0x493ab2
00493a64 mov eax, dword ptr [esi + 0x170]
00493a6a fld dword ptr [eax + 0xec]
00493a70 mov ecx, esi
00493a72 fcompp 
00493a74 fnstsw ax
00493a76 test ah, 5
00493a79 jp 0x493aa1
00493a7b mov byte ptr [esi + 0x104], 0xff
00493a82 fld dword ptr [esi + 0xf4]
00493a88 mov edx, dword ptr [esi]
00493a8a fchs 
00493a8c mov eax, dword ptr [edx + 0xc]
00493a8f fstp dword ptr [esi + 0xf4]
00493a95 push 5
00493a97 call eax
00493a99 pop edi
00493a9a pop esi
00493a9b pop ebp
00493a9c pop ebx
00493a9d mov esp, ebp
00493a9f pop ebp
00493aa0 ret 
00493aa1 mov edx, dword ptr [esi]
00493aa3 mov eax, dword ptr [edx + 0xc]
00493aa6 push 6
00493aa8 call eax
00493aaa pop edi
00493aab pop esi
00493aac pop ebp
00493aad pop ebx
00493aae mov esp, ebp
00493ab0 pop ebp
00493ab1 ret 
00493ab2 mov edx, dword ptr [esi + 0x170]
00493ab8 fld dword ptr [edx + 0xec]
00493abe fcompp 
00493ac0 fnstsw ax
00493ac2 test ah, 0x41
00493ac5 jne 0x493af0
00493ac7 neg cl
00493ac9 mov byte ptr [esi + 0x104], cl
00493acf fld dword ptr [esi + 0xf4]
00493ad5 mov eax, dword ptr [esi]
00493ad7 fchs 
00493ad9 mov edx, dword ptr [eax + 0xc]
00493adc fstp dword ptr [esi + 0xf4]
00493ae2 push 5
00493ae4 mov ecx, esi
00493ae6 call edx
00493ae8 pop edi
00493ae9 pop esi
00493aea pop ebp
00493aeb pop ebx
00493aec mov esp, ebp
00493aee pop ebp
00493aef ret 
00493af0 mov eax, dword ptr [esi]
00493af2 mov edx, dword ptr [eax + 0xc]
00493af5 push 6
00493af7 mov ecx, esi
00493af9 call edx
00493afb pop edi
00493afc pop esi
00493afd pop ebp
00493afe pop ebx
00493aff mov esp, ebp
00493b01 pop ebp
00493b02 ret 
00493b03 mov ecx, esi
00493b05 call 0x487ea0
00493b0a test al, al
00493b0c je 0x4a3dcc
00493b12 mov ecx, esi
00493b14 call 0x4397f0
00493b19 fstp dword ptr [esi + 0xf0]
00493b1f fldz 
00493b21 fstp dword ptr [esi + 0xf8]
00493b27 cmp word ptr [esi + 0x13e], 5
00493b2f jge 0x493b4f
00493b31 lea ecx, [esi + 4]
00493b34 call 0x438bb0
00493b39 mov eax, dword ptr [esi]
00493b3b mov edx, dword ptr [eax + 8]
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