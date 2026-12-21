FUNCTION 468e80
00468e80 mov al, byte ptr [esp + 4]
00468e84 push esi
00468e85 mov esi, ecx
00468e87 cmp byte ptr [esi + 0x5e6], al
00468e8d jg 0x468e95
00468e8f xor al, al
00468e91 pop esi
00468e92 ret 4
00468e95 push ebx
00468e96 push ebp
00468e97 movsx ebx, al
00468e9a push edi
00468e9b mov edi, dword ptr [esi + 0x52c]
00468ea1 lea ebp, [esi + 0x5e8]
00468ea7 push ebx
00468ea8 mov ecx, ebp
00468eaa call 0x456c80
00468eaf movzx eax, word ptr [eax + 2]
00468eb3 xor ecx, ecx
00468eb5 cmp edi, 2
00468eb8 sete cl
00468ebb sub eax, ecx
00468ebd cmp eax, 1
00468ec0 jge 0x468ec9
00468ec2 mov eax, 1
00468ec7 jmp 0x468ee5
00468ec9 mov edi, dword ptr [esi + 0x52c]
00468ecf push ebx
00468ed0 mov ecx, ebp
00468ed2 call 0x456c80
00468ed7 movzx eax, word ptr [eax + 2]
00468edb xor edx, edx
00468edd cmp edi, 2
00468ee0 sete dl
00468ee3 sub eax, edx
00468ee5 mov cl, byte ptr [esi + 0x5e6]
00468eeb movsx edx, cl
00468eee cmp edx, eax
00468ef0 jge 0x468efb
00468ef2 test cl, cl
00468ef4 jle 0x468f04
00468ef6 cmp edi, 0xb
00468ef9 jne 0x468f04
00468efb pop edi
00468efc pop ebp
00468efd pop ebx
00468efe mov al, 1
00468f00 pop esi
00468f01 ret 4
00468f04 pop edi
00468f05 pop ebp
00468f06 pop ebx
00468f07 xor al, al
00468f09 pop esi
00468f0a ret 4
00468f0d int3 
00468f0e int3 
00468f0f int3 
00468f10 push esi
00468f11 mov esi, ecx
00468f13 cmp byte ptr [esi + 0x7cc], 2
00468f1a je 0x468f20
00468f1c xor al, al
00468f1e pop esi
00468f1f ret 
00468f20 cmp byte ptr [esi + 0x5e6], 0
00468f27 jle 0x468f1c
00468f29 push edi
00468f2a lea edi, [esi + 0x5e8]
00468f30 push 0
00468f32 mov ecx, edi
00468f34 call 0x456c80
00468f39 movsx ecx, byte ptr [esi + 0x350]
00468f40 movsx eax, word ptr [eax]
00468f43 imul ecx, ecx, 0x154
00468f49 mov edx, dword ptr [0x8985e8]
00468f4f push 0
00468f51 push eax
00468f52 lea ecx, [ecx + edx + 0x1d4]
00468f59 call 0x4366e0
00468f5e cmp byte ptr [esi + 0x6f5], 0
00468f65 je 0x468fab
00468f67 push 0
00468f69 mov ecx, edi
00468f6b call 0x456c80
00468f70 cmp word ptr [eax], 0xc8
00468f75 jge 0x468fab
00468f77 push 0
00468f79 mov ecx, edi
00468f7b call 0x456c80
00468f80 movsx edx, word ptr [eax]
00468f83 mov ecx, dword ptr [esi + 0x6ec]
00468f89 mov eax, dword ptr [esi + 0x34c]
00468f8f push ecx
00468f90 mov ecx, dword ptr [esi + 0x170]
00468f96 push edx
00468f97 mov edx, dword ptr [ecx + 0x34c]
00468f9d push eax
00468f9e push edx
00468f9f call 0x43df50
00468fa4 mov ecx, eax
00468fa6 call 0x42f680
00468fab mov ecx, esi
00468fad call 0x468d10
00468fb2 cmp byte ptr [esi + 0x5e6], 0
00468fb9 jle 0x46904b
00468fbf push ebp
FUNCTION 487990
00487990 push esi
00487991 mov esi, ecx
00487993 test byte ptr [esi + 0x7c4], 0x20
0048799a je 0x487aa6
004879a0 cmp byte ptr [esi + 0x80e], 0
004879a7 jne 0x487aa6
004879ad movzx eax, word ptr [esi + 0x13c]
004879b4 cmp ax, 0x96
004879b8 jl 0x487aa6
004879be cmp ax, 0x9d
004879c2 jg 0x487aa6
004879c8 cmp word ptr [esi + 0x4a0], 0xc8
004879d1 jge 0x4879e0
004879d3 cmp dword ptr [esi + 0x52c], 0
004879da jne 0x487aa6
004879e0 cmp dword ptr [esi + 0x758], 0
004879e7 movsx eax, byte ptr [esi + 0x104]
004879ee jle 0x487a69
004879f0 mov ecx, dword ptr [esi + 0x754]
004879f6 imul eax, ecx
004879f9 test eax, eax
004879fb jg 0x487a36
004879fd jge 0x487a32
004879ff fldz 
00487a01 mov ecx, esi
00487a03 fstp dword ptr [esi + 0x12c]
00487a09 call 0x46d950
00487a0e mov eax, dword ptr [esi]
00487a10 mov edx, dword ptr [eax + 8]
00487a13 push 0xde
00487a18 mov ecx, esi
00487a1a call edx
00487a1c cmp dword ptr [esi + 0x52c], 0
00487a23 je 0x487a65
00487a25 push 1
00487a27 mov ecx, esi
00487a29 call 0x463a00
00487a2e mov al, 1
00487a30 pop esi
00487a31 ret 
00487a32 test ecx, ecx
00487a34 jne 0x487aa6
00487a36 fldz 
00487a38 mov ecx, esi
00487a3a fstp dword ptr [esi + 0x12c]
00487a40 call 0x46d950
00487a45 mov eax, dword ptr [esi]
00487a47 mov edx, dword ptr [eax + 8]
00487a4a push 0xdc
00487a4f mov ecx, esi
00487a51 call edx
00487a53 cmp dword ptr [esi + 0x52c], 0
00487a5a je 0x487a65
00487a5c push 1
00487a5e mov ecx, esi
00487a60 call 0x463a00
00487a65 mov al, 1
00487a67 pop esi
00487a68 ret 
00487a69 imul eax, dword ptr [esi + 0x754]
00487a70 fldz 
00487a72 fstp dword ptr [esi + 0x12c]
00487a78 test eax, eax
00487a7a jle 0x487a91
00487a7c call 0x46d950
00487a81 mov edx, dword ptr [esi]
00487a83 mov eax, dword ptr [edx + 8]
00487a86 push 0xdf
00487a8b mov ecx, esi
00487a8d call eax
00487a8f jmp 0x487a53
00487a91 call 0x46d950
00487a96 mov edx, dword ptr [esi]
00487a98 mov eax, dword ptr [edx + 8]
00487a9b push 0xe0
00487aa0 mov ecx, esi
00487aa2 call eax
00487aa4 jmp 0x487a53
00487aa6 xor al, al
00487aa8 pop esi
00487aa9 ret 
00487aaa int3 
00487aab int3 
00487aac int3 
00487aad int3 
00487aae int3 
00487aaf int3 
00487ab0 push esi
00487ab1 mov esi, ecx
00487ab3 test byte ptr [esi + 0x7c4], 0x20
00487aba je 0x487b5c
00487ac0 cmp byte ptr [esi + 0x80e], 0
00487ac7 jne 0x487b5c
00487acd cmp word ptr [esi + 0x13c], 0x9e
00487ad6 jne 0x487b5c
00487adc cmp word ptr [esi + 0x4a0], 0xc8
00487ae5 jge 0x487af0
00487ae7 cmp dword ptr [esi + 0x52c], 0
00487aee jne 0x487b5c
00487af0 movsx eax, byte ptr [esi + 0x104]
00487af7 fldz 
00487af9 imul eax, dword ptr [esi + 0x754]
00487b00 fstp dword ptr [esi + 0x12c]
00487b06 test eax, eax
00487b08 jle 0x487b33
00487b0a call 0x46d950
00487b0f mov edx, dword ptr [esi]
00487b11 mov eax, dword ptr [edx + 8]
00487b14 push 0xe2
00487b19 mov ecx, esi
00487b1b call eax
00487b1d cmp dword ptr [esi + 0x52c], 0
00487b24 je 0x487b2f
00487b26 push 1
00487b28 mov ecx, esi
00487b2a call 0x463a00
00487b2f mov al, 1
00487b31 pop esi
00487b32 ret 
00487b33 call 0x46d950
00487b38 mov edx, dword ptr [esi]
00487b3a mov eax, dword ptr [edx + 8]
00487b3d push 0xe1
00487b42 mov ecx, esi
00487b44 call eax
00487b46 cmp dword ptr [esi + 0x52c], 0
00487b4d je 0x487b2f
00487b4f push 1
00487b51 mov ecx, esi
00487b53 call 0x463a00
00487b58 mov al, 1
00487b5a pop esi
00487b5b ret 
00487b5c xor al, al
00487b5e pop esi
00487b5f ret 
FUNCTION 48a700
0048a700 sub esp, 8
0048a703 push ebx
0048a704 mov ebx, dword ptr [esp + 0x10]
0048a708 push esi
0048a709 mov esi, ecx
0048a70b cmp dword ptr [esi + 0x758], 0
0048a712 push edi
0048a713 jne 0x48a722
0048a715 cmp dword ptr [esi + 0x754], 0
0048a71c je 0x48a7d9
0048a722 lea eax, [esp + 0x18]
0048a726 push eax
0048a727 lea ecx, [esp + 0x10]
0048a72b push ecx
0048a72c mov ecx, dword ptr [esi + 0x160]
0048a732 mov dword ptr [esp + 0x20], 0x2b2
0048a73a call 0x43f2f0
0048a73f mov edi, eax
0048a741 cmp dword ptr [edi], 0
0048a744 jne 0x48a74b
0048a746 call 0x81ff70
0048a74b mov edx, dword ptr [edi]
0048a74d mov eax, dword ptr [edi + 4]
0048a750 cmp eax, dword ptr [edx + 4]
0048a753 jne 0x48a75a
0048a755 call 0x81ff70
0048a75a mov ecx, dword ptr [edi + 4]
0048a75d mov edx, dword ptr [ecx + 0x10]
0048a760 movsx eax, word ptr [edx + 0x10]
0048a764 cmp ebx, eax
0048a766 jg 0x48a7d9
0048a768 lea edi, [esi + 0x5e8]
0048a76e push 0
0048a770 mov ecx, edi
0048a772 call 0x456c80
0048a777 cmp word ptr [eax], 0x64
0048a77b jl 0x48a7d9
0048a77d push 0
0048a77f mov ecx, edi
0048a781 call 0x456c80
0048a786 cmp word ptr [eax], 0xc7
0048a78b jg 0x48a7d9
0048a78d movzx ecx, word ptr [esi + 0x13c]
0048a794 cmp cx, 0x12b
0048a799 jle 0x48a7aa
0048a79b mov eax, dword ptr [esi + 0x190]
0048a7a1 test eax, eax
0048a7a3 je 0x48a7aa
0048a7a5 cmp eax, 3
0048a7a8 jne 0x48a7b1
0048a7aa cmp cx, 0x12c
0048a7af jge 0x48a7d9
0048a7b1 fldz 
0048a7b3 mov ecx, esi
0048a7b5 fstp dword ptr [esi + 0x12c]
0048a7bb call 0x46d950
0048a7c0 mov edx, dword ptr [esi]
0048a7c2 mov eax, dword ptr [edx + 8]
0048a7c5 push 0x2b2
0048a7ca mov ecx, esi
0048a7cc call eax
0048a7ce pop edi
0048a7cf pop esi
0048a7d0 mov al, 1
0048a7d2 pop ebx
0048a7d3 add esp, 8
0048a7d6 ret 4
0048a7d9 lea edi, [esi + 0x5e8]
0048a7df push 0
0048a7e1 mov ecx, edi
0048a7e3 call 0x456c80
0048a7e8 cmp word ptr [eax], 2
0048a7ec je 0x48a86a
0048a7ee push 0
0048a7f0 mov ecx, edi
0048a7f2 call 0x456c80
0048a7f7 cmp word ptr [eax], 4
0048a7fb je 0x48a86a
0048a7fd push 0
0048a7ff mov ecx, edi
0048a801 call 0x456c80
0048a806 cmp word ptr [eax], 5
0048a80a je 0x48a86a
0048a80c push 0
0048a80e mov ecx, edi
0048a810 call 0x456c80
0048a815 cmp word ptr [eax], 6
0048a819 je 0x48a86a
0048a81b push 0
0048a81d mov ecx, edi
0048a81f call 0x456c80
0048a824 cmp word ptr [eax], 0xa
0048a828 je 0x48a86a
0048a82a push 0
0048a82c mov ecx, edi
0048a82e call 0x456c80
0048a833 cmp word ptr [eax], 0xe
0048a837 je 0x48a86a
0048a839 push 0
0048a83b mov ecx, edi
0048a83d call 0x456c80
0048a842 cmp word ptr [eax], 0x11
0048a846 je 0x48a86a
0048a848 push 0
0048a84a mov ecx, edi
0048a84c call 0x456c80
0048a851 cmp word ptr [eax], 0x12
0048a855 je 0x48a86a
0048a857 push 0
0048a859 mov ecx, edi
0048a85b call 0x456c80
0048a860 cmp word ptr [eax], 0x13
0048a864 jne 0x48a920
0048a86a test ebx, ebx
0048a86c jg 0x48a920
0048a872 movzx ecx, word ptr [esi + 0x13c]
0048a879 cmp cx, 0x12b
0048a87e jle 0x48a88f
0048a880 mov eax, dword ptr [esi + 0x190]
0048a886 test eax, eax
0048a888 je 0x48a88f
0048a88a cmp eax, 3
0048a88d jne 0x48a89a
0048a88f cmp cx, 0x12c
0048a894 jge 0x48a920
0048a89a push 0
0048a89c mov ecx, edi
0048a89e call 0x456c80
0048a8a3 fldz 
0048a8a5 mov cx, word ptr [eax]
0048a8a8 fstp dword ptr [esi + 0x12c]
0048a8ae mov word ptr [esi + 0x7d0], cx
0048a8b5 mov ecx, esi
0048a8b7 call 0x46d950
0048a8bc mov edx, dword ptr [esi]
0048a8be mov eax, dword ptr [edx + 8]
0048a8c1 push 0x2b3
0048a8c6 mov ecx, esi
0048a8c8 call eax
0048a8ca push 0x3c
0048a8cc push 0
0048a8ce push 0
0048a8d0 mov ecx, esi
0048a8d2 call 0x469c70
0048a8d7 mov ecx, esi
0048a8d9 call 0x483d60
0048a8de fld dword ptr [esi + 0xf0]
0048a8e4 fadd qword ptr [0x857b20]
0048a8ea movzx ecx, byte ptr [esi + 0x104]
0048a8f1 push 1
0048a8f3 push ecx
0048a8f4 fstp dword ptr [esp + 0x20]
0048a8f8 sub esp, 8
0048a8fb fld dword ptr [esp + 0x28]
0048a8ff mov ecx, esi
0048a901 fstp dword ptr [esp + 4]
0048a905 fld dword ptr [esi + 0xec]
0048a90b fstp dword ptr [esp]
0048a90e push 0x47
0048a910 call 0x438ce0
0048a915 pop edi
0048a916 pop esi
0048a917 mov al, 1
0048a919 pop ebx
0048a91a add esp, 8
0048a91d ret 4
0048a920 push 0
0048a922 mov ecx, edi
0048a924 call 0x456c80
0048a929 cmp word ptr [eax], 7
0048a92d je 0x48a960
0048a92f push 0
0048a931 mov ecx, edi
0048a933 call 0x456c80
0048a938 cmp word ptr [eax], 0x10
0048a93c je 0x48a960
0048a93e push 0
0048a940 mov ecx, edi
0048a942 call 0x456c80
0048a947 cmp word ptr [eax], 0x11
0048a94b je 0x48a960
0048a94d push 0
0048a94f mov ecx, edi
0048a951 call 0x456c80
0048a956 cmp word ptr [eax], 0x14
0048a95a jne 0x48aa17
0048a960 cmp ebx, 0x32
0048a963 jg 0x48aa17
0048a969 movzx ecx, word ptr [esi + 0x13c]
0048a970 cmp cx, 0x12b
0048a975 jle 0x48a986
0048a977 mov eax, dword ptr [esi + 0x190]
0048a97d test eax, eax
0048a97f je 0x48a986
0048a981 cmp eax, 3
0048a984 jne 0x48a991
0048a986 cmp cx, 0x12c
0048a98b jge 0x48aa17
0048a991 push 0
0048a993 mov ecx, edi
0048a995 call 0x456c80
0048a99a fldz 
0048a99c mov dx, word ptr [eax]
0048a99f fstp dword ptr [esi + 0x12c]
0048a9a5 mov ecx, esi
0048a9a7 mov word ptr [esi + 0x7d0], dx
0048a9ae call 0x46d950
0048a9b3 mov eax, dword ptr [esi]
0048a9b5 mov edx, dword ptr [eax + 8]
0048a9b8 push 0x2b3
0048a9bd mov ecx, esi
0048a9bf call edx
0048a9c1 push 0x3c
0048a9c3 push 0
0048a9c5 push 0
0048a9c7 mov ecx, esi
0048a9c9 call 0x469c70
0048a9ce mov ecx, esi
0048a9d0 call 0x483d60
0048a9d5 fld dword ptr [esi + 0xf0]
0048a9db fadd qword ptr [0x857b20]
0048a9e1 movzx eax, byte ptr [esi + 0x104]
0048a9e8 push 1
0048a9ea push eax
0048a9eb fstp dword ptr [esp + 0x20]
0048a9ef sub esp, 8
0048a9f2 fld dword ptr [esp + 0x28]
0048a9f6 mov ecx, esi
0048a9f8 fstp dword ptr [esp + 4]
0048a9fc fld dword ptr [esi + 0xec]
0048aa02 fstp dword ptr [esp]
0048aa05 push 0x47
0048aa07 call 0x438ce0
0048aa0c pop edi
0048aa0d pop esi
0048aa0e mov al, 1
0048aa10 pop ebx
0048aa11 add esp, 8
0048aa14 ret 4
0048aa17 push 0
0048aa19 mov ecx, edi
0048aa1b call 0x456c80
0048aa20 cmp word ptr [eax], 8
0048aa24 jne 0x48aa9e
0048aa26 cmp ebx, 0x32
0048aa29 jg 0x48aa9e
0048aa2b movzx ecx, word ptr [esi + 0x13c]
0048aa32 cmp cx, 0x12b
0048aa37 jle 0x48aa48
0048aa39 mov eax, dword ptr [esi + 0x190]
0048aa3f test eax, eax
0048aa41 je 0x48aa48
0048aa43 cmp eax, 3
0048aa46 jne 0x48aa4f
0048aa48 cmp cx, 0x12c
0048aa4d jge 0x48aa9e
0048aa4f push 0
0048aa51 mov ecx, edi
0048aa53 call 0x456c80
0048aa58 fldz 
0048aa5a mov cx, word ptr [eax]
0048aa5d fstp dword ptr [esi + 0x12c]
0048aa63 mov word ptr [esi + 0x7d0], cx
0048aa6a mov ecx, esi
0048aa6c call 0x46d950
0048aa71 mov edx, dword ptr [esi]
0048aa73 mov eax, dword ptr [edx + 8]
0048aa76 push 0x2b9
0048aa7b mov ecx, esi
0048aa7d call eax
0048aa7f push 0x3c
0048aa81 push 0
0048aa83 push 0
0048aa85 mov ecx, esi
0048aa87 call 0x469c70
0048aa8c mov ecx, esi
0048aa8e call 0x483d60
0048aa93 pop edi
0048aa94 pop esi
0048aa95 mov al, 1
0048aa97 pop ebx
0048aa98 add esp, 8
0048aa9b ret 4
0048aa9e push 0
0048aaa0 mov ecx, edi
0048aaa2 call 0x456c80
0048aaa7 cmp word ptr [eax], 0xb
0048aaab jne 0x48ab68
0048aab1 cmp ebx, 0x32
0048aab4 jg 0x48ab68
0048aaba movzx ecx, word ptr [esi + 0x13c]
0048aac1 cmp cx, 0x12b
0048aac6 jle 0x48aad7
0048aac8 mov eax, dword ptr [esi + 0x190]
0048aace test eax, eax
0048aad0 je 0x48aad7
0048aad2 cmp eax, 3
0048aad5 jne 0x48aae2
0048aad7 cmp cx, 0x12c
0048aadc jge 0x48ab68
0048aae2 push 0
0048aae4 mov ecx, edi
0048aae6 call 0x456c80
0048aaeb fldz 
0048aaed mov cx, word ptr [eax]
0048aaf0 fstp dword ptr [esi + 0x12c]
0048aaf6 mov word ptr [esi + 0x7d0], cx
0048aafd mov ecx, esi
0048aaff call 0x46d950
0048ab04 mov edx, dword ptr [esi]
0048ab06 mov eax, dword ptr [edx + 8]
0048ab09 push 0x2ba
0048ab0e mov ecx, esi
0048ab10 call eax
0048ab12 push 0x3c
0048ab14 push 0
0048ab16 push 0
0048ab18 mov ecx, esi
0048ab1a call 0x469c70
0048ab1f mov ecx, esi
0048ab21 call 0x483d60
0048ab26 fld dword ptr [esi + 0xf0]
0048ab2c fadd qword ptr [0x857b20]
0048ab32 movzx ecx, byte ptr [esi + 0x104]
0048ab39 push 1
0048ab3b push ecx
0048ab3c fstp dword ptr [esp + 0x20]
0048ab40 sub esp, 8
0048ab43 fld dword ptr [esp + 0x28]
0048ab47 mov ecx, esi
0048ab49 fstp dword ptr [esp + 4]
0048ab4d fld dword ptr [esi + 0xec]
0048ab53 fstp dword ptr [esp]
0048ab56 push 0x47
0048ab58 call 0x438ce0
0048ab5d pop edi
0048ab5e pop esi
0048ab5f mov al, 1
0048ab61 pop ebx
0048ab62 add esp, 8
0048ab65 ret 4
0048ab68 push 0
0048ab6a mov ecx, edi
0048ab6c call 0x456c80
0048ab71 cmp word ptr [eax], 3
0048ab75 jne 0x48ac4a
0048ab7b cmp ebx, 0x32
0048ab7e jg 0x48ac4a
0048ab84 movzx ecx, word ptr [esi + 0x13c]
0048ab8b cmp cx, 0x12b
0048ab90 jle 0x48aba1
0048ab92 mov eax, dword ptr [esi + 0x190]
0048ab98 test eax, eax
0048ab9a je 0x48aba1
0048ab9c cmp eax, 3
0048ab9f jne 0x48abac
0048aba1 cmp cx, 0x12c
0048aba6 jge 0x48ac4a
0048abac push 0
0048abae mov ecx, edi
0048abb0 call 0x456c80
0048abb5 fldz 
0048abb7 mov dx, word ptr [eax]
0048abba fstp dword ptr [esi + 0x12c]
0048abc0 mov ecx, esi
0048abc2 mov word ptr [esi + 0x7d0], dx
0048abc9 call 0x46d950
0048abce mov eax, dword ptr [esi]
0048abd0 mov edx, dword ptr [eax + 8]
0048abd3 push 0xc8
0048abd8 mov ecx, esi
0048abda call edx
0048abdc push 0x12c
0048abe1 push 0x190
0048abe6 mov ecx, esi
0048abe8 call 0x47a9e0
0048abed push 0x3c
0048abef push 0
0048abf1 push 0
0048abf3 mov ecx, esi
0048abf5 call 0x469c70
0048abfa mov ecx, esi
0048abfc call 0x483d60
0048ac01 fld dword ptr [esi + 0xf0]
0048ac07 fadd qword ptr [0x857b20]
0048ac0d movzx eax, byte ptr [esi + 0x104]
0048ac14 push 1
0048ac16 push eax
0048ac17 fstp dword ptr [esp + 0x20]
0048ac1b sub esp, 8
0048ac1e fld dword ptr [esp + 0x28]
0048ac22 mov ecx, esi
0048ac24 fstp dword ptr [esp + 4]
0048ac28 fld dword ptr [esi + 0xec]
0048ac2e fstp dword ptr [esp]
0048ac31 push 0x47
0048ac33 call 0x438ce0
0048ac38 pop edi
0048ac39 mov byte ptr [esi + 0x836], 1
0048ac40 pop esi
0048ac41 mov al, 1
0048ac43 pop ebx
0048ac44 add esp, 8
0048ac47 ret 4
0048ac4a push 0x2b8
0048ac4f mov ecx, esi
0048ac51 call 0x489610
0048ac56 movsx ecx, ax
0048ac59 cmp ebx, ecx
0048ac5b jg 0x48acd6
0048ac5d push 0
0048ac5f mov ecx, edi
0048ac61 call 0x456c80
0048ac66 cmp word ptr [eax], 0xd
0048ac6a jne 0x48acd6
0048ac6c movzx eax, word ptr [esi + 0x13c]
0048ac73 cmp ax, 0x96
0048ac77 jl 0x48acd6
0048ac79 cmp ax, 0x9d
0048ac7d jg 0x48acd6
0048ac7f cmp ax, 0x12b
0048ac83 jle 0x48ac94
0048ac85 mov ecx, dword ptr [esi + 0x190]
0048ac8b test ecx, ecx
0048ac8d je 0x48ac94
0048ac8f cmp ecx, 3
0048ac92 jne 0x48ac9a
0048ac94 cmp ax, 0x12c
0048ac98 jge 0x48acd6
0048ac9a fldz 
0048ac9c push 0x3c
0048ac9e push 0
0048aca0 fstp dword ptr [esi + 0x12c]
0048aca6 push 0
0048aca8 mov ecx, esi
0048acaa call 0x469c70
0048acaf mov ecx, esi
0048acb1 call 0x483d60
0048acb6 mov ecx, esi
0048acb8 call 0x46d950
0048acbd mov edx, dword ptr [esi]
0048acbf mov eax, dword ptr [edx + 8]
0048acc2 push 0x2b8
0048acc7 mov ecx, esi
0048acc9 call eax
0048accb pop edi
0048accc pop esi
0048accd mov al, 1
0048accf pop ebx
0048acd0 add esp, 8
0048acd3 ret 4
0048acd6 cmp byte ptr [esi + 0x83c], 0
0048acdd jne 0x48ae0f
0048ace3 push 0
0048ace5 mov ecx, edi
0048ace7 call 0x456c80
0048acec cmp word ptr [eax], 0xc
0048acf0 jne 0x48ae0f
0048acf6 movzx eax, word ptr [esi + 0x13c]
0048acfd cmp ax, 0x96
0048ad01 jl 0x48ae0f
0048ad07 cmp ax, 0x9e
0048ad0b jg 0x48ae0f
0048ad11 cmp ax, 0x12b
0048ad15 jle 0x48ad26
0048ad17 mov ecx, dword ptr [esi + 0x190]
0048ad1d test ecx, ecx
0048ad1f je 0x48ad26
0048ad21 cmp ecx, 3
0048ad24 jne 0x48ad30
0048ad26 cmp ax, 0x12c
0048ad2a jge 0x48ae0f
0048ad30 push ebp
0048ad31 mov ecx, esi
0048ad33 call 0x46d950
0048ad38 mov al, byte ptr [esi + 0x5e6]
0048ad3e test al, al
0048ad40 mov ebp, 0xa0
0048ad45 jle 0x48ad79
0048ad47 xor ebx, ebx
0048ad49 test al, al
0048ad4b jle 0x48ad79
0048ad4d lea ecx, [ecx]
0048ad50 push ebx
0048ad51 mov ecx, edi
0048ad53 call 0x456c80
0048ad58 cmp word ptr [eax], 0xc
0048ad5c jne 0x48ad6b
0048ad5e sub ebp, 0x14
0048ad61 cmp ebp, 0x50
0048ad64 jge 0x48ad6b
0048ad66 mov ebp, 0x50
0048ad6b movsx ecx, byte ptr [esi + 0x5e6]
0048ad72 add ebx, 1
0048ad75 cmp ebx, ecx
0048ad77 jl 0x48ad50
0048ad79 push ebp
0048ad7a push 0xc8
0048ad7f mov ecx, esi
0048ad81 call 0x47a9e0
0048ad86 fld dword ptr [0x85b3b0]
0048ad8c movzx eax, word ptr [esi + 0x13c]
0048ad93 fstp dword ptr [esi + 0x838]
0048ad99 cmp ax, 0x9a
0048ad9d mov byte ptr [esi + 0x83c], 1
0048ada4 pop ebp
0048ada5 jl 0x48adcd
0048ada7 cmp ax, 0x9d
0048adab jg 0x48adcd
0048adad fld dword ptr [esi + 0xf0]
0048adb3 movzx edx, byte ptr [esi + 0x104]
0048adba fadd qword ptr [0x857990]
0048adc0 push 1
0048adc2 push edx
0048adc3 fstp dword ptr [esp + 0x20]
0048adc7 fld dword ptr [esp + 0x20]
0048adcb jmp 0x48adeb
0048adcd fld dword ptr [esi + 0xf0]
0048add3 movzx eax, byte ptr [esi + 0x104]
0048adda fadd qword ptr [0x857b20]
0048ade0 push 1
0048ade2 push eax
0048ade3 fstp dword ptr [esp + 0x20]
0048ade7 fld dword ptr [esp + 0x20]
0048adeb sub esp, 8
0048adee fstp dword ptr [esp + 4]
0048adf2 mov ecx, esi
0048adf4 fld dword ptr [esi + 0xec]
0048adfa fstp dword ptr [esp]
0048adfd push 0x47
0048adff call 0x438ce0
0048ae04 pop edi
0048ae05 pop esi
0048ae06 mov al, 1
0048ae08 pop ebx
0048ae09 add esp, 8
0048ae0c ret 4
0048ae0f push 0x2b7
0048ae14 mov ecx, esi
0048ae16 call 0x489610
0048ae1b movsx ecx, ax
0048ae1e cmp ebx, ecx
FUNCTION 4ae670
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
004ae900 ret 
004ae901 cmp byte ptr [esi + 0x801], 0
004ae908 jne 0x4ae918
004ae90a add dword ptr [esi + 0x4c8], 1
004ae911 mov byte ptr [esi + 0x801], 1
004ae918 mov ecx, esi
004ae91a call 0x483ce0
004ae91f mov ecx, esi
004ae921 call 0x489660
004ae926 push ebp
004ae927 push 0x208
004ae92c mov ecx, esi
004ae92e call 0x487ba0
004ae933 pop ebp
004ae934 pop edi
004ae935 pop esi
004ae936 pop ebx
004ae937 add esp, 8
004ae93a ret 
004ae93b cmp byte ptr [esi + 0x802], 0
004ae942 jne 0x4ae952
004ae944 add dword ptr [esi + 0x4c8], 1
004ae94b mov byte ptr [esi + 0x802], 1
004ae952 mov ecx, esi
004ae954 call 0x483ce0
004ae959 mov ecx, esi
004ae95b call 0x489660
004ae960 push ebp
004ae961 push 0x21c
004ae966 mov ecx, esi
004ae968 call 0x487ba0
004ae96d pop ebp
004ae96e pop edi
004ae96f pop esi
004ae970 pop ebx
004ae971 add esp, 8
004ae974 ret 
004ae975 cmp byte ptr [esi + 0x803], 0
004ae97c jne 0x4ae98c
004ae97e add dword ptr [esi + 0x4c8], 1
004ae985 mov byte ptr [esi + 0x803], 1
004ae98c mov ecx, esi
004ae98e call 0x483ce0
004ae993 mov ecx, esi
004ae995 call 0x489660
004ae99a push ebp
004ae99b push 0x230
004ae9a0 mov ecx, esi
004ae9a2 call 0x487ba0
004ae9a7 pop ebp
004ae9a8 pop edi
004ae9a9 pop esi
004ae9aa pop ebx
004ae9ab add esp, 8
004ae9ae ret 
004ae9af cmp byte ptr [esi + 0x800], 0
004ae9b6 jne 0x4ae9c6
004ae9b8 add dword ptr [esi + 0x4c8], 1
004ae9bf mov byte ptr [esi + 0x800], 1
004ae9c6 mov ecx, esi
004ae9c8 call 0x483ce0
004ae9cd mov ecx, esi
004ae9cf call 0x489660
004ae9d4 push ebp
004ae9d5 push 0x1f9
004ae9da mov ecx, esi
004ae9dc call 0x487ba0
004ae9e1 pop ebp
004ae9e2 pop edi
004ae9e3 pop esi
004ae9e4 pop ebx
004ae9e5 add esp, 8
004ae9e8 ret 
004ae9e9 cmp byte ptr [esi + 0x801], 0
004ae9f0 jne 0x4aea00
004ae9f2 add dword ptr [esi + 0x4c8], 1
004ae9f9 mov byte ptr [esi + 0x801], 1
004aea00 mov ecx, esi
004aea02 call 0x483ce0
004aea07 mov ecx, esi
004aea09 call 0x489660
004aea0e push ebp
004aea0f push 0x20d
004aea14 mov ecx, esi
004aea16 call 0x487ba0
004aea1b pop ebp
004aea1c pop edi
004aea1d pop esi
004aea1e pop ebx
004aea1f add esp, 8
004aea22 ret 
004aea23 cmp byte ptr [esi + 0x8ba], 0
004aea2a jne 0x4aeb93
004aea30 cmp byte ptr [esi + 0x802], 0
004aea37 jne 0x4aea47
004aea39 add dword ptr [esi + 0x4c8], 1
004aea40 mov byte ptr [esi + 0x802], 1
004aea47 mov ecx, esi
004aea49 call 0x483ce0
004aea4e mov ecx, esi
004aea50 mov byte ptr [esi + 0x8ba], 1
004aea57 call 0x489660
004aea5c push ebp
004aea5d push 0x221
004aea62 mov ecx, esi
004aea64 call 0x487ba0
004aea69 pop ebp
004aea6a pop edi
004aea6b pop esi
004aea6c pop ebx
004aea6d add esp, 8
004aea70 ret 
004aea71 cmp byte ptr [esi + 0x803], 0
004aea78 jne 0x4aea88
004aea7a add dword ptr [esi + 0x4c8], 1
004aea81 mov byte ptr [esi + 0x803], 1
004aea88 mov ecx, esi
004aea8a call 0x483ce0
004aea8f mov ecx, esi
004aea91 call 0x489660
004aea96 push ebp
004aea97 push 0x235
004aea9c mov ecx, esi
004aea9e call 0x487ba0
004aeaa3 pop ebp
004aeaa4 pop edi
004aeaa5 pop esi
004aeaa6 pop ebx
004aeaa7 add esp, 8
004aeaaa ret 
004aeaab cmp byte ptr [esi + 0x800], 0
004aeab2 jne 0x4aeac2
004aeab4 add dword ptr [esi + 0x4c8], 1
004aeabb mov byte ptr [esi + 0x800], 1
004aeac2 mov ecx, esi
004aeac4 call 0x483ce0
004aeac9 mov ecx, esi
004aeacb call 0x489660
004aead0 push ebp
004aead1 push 0x1fe
004aead6 mov ecx, esi
004aead8 call 0x487ba0
004aeadd pop ebp
004aeade pop edi
004aeadf pop esi
004aeae0 pop ebx
004aeae1 add esp, 8
004aeae4 ret 
004aeae5 cmp byte ptr [esi + 0x801], 0
004aeaec jne 0x4aeafc
004aeaee add dword ptr [esi + 0x4c8], 1
004aeaf5 mov byte ptr [esi + 0x801], 1
004aeafc mov ecx, esi
004aeafe call 0x483ce0
004aeb03 mov ecx, esi
004aeb05 call 0x489660
004aeb0a push ebp
004aeb0b push 0x212
004aeb10 mov ecx, esi
004aeb12 call 0x487ba0
004aeb17 pop ebp
004aeb18 pop edi
004aeb19 pop esi
004aeb1a pop ebx
004aeb1b add esp, 8
004aeb1e ret 
004aeb1f cmp byte ptr [esi + 0x802], 0
004aeb26 jne 0x4aeb36
004aeb28 add dword ptr [esi + 0x4c8], 1
004aeb2f mov byte ptr [esi + 0x802], 1
004aeb36 mov ecx, esi
004aeb38 call 0x483ce0
004aeb3d mov ecx, esi
004aeb3f call 0x489660
004aeb44 push ebp
004aeb45 push 0x226
004aeb4a mov ecx, esi
004aeb4c call 0x487ba0
004aeb51 pop ebp
004aeb52 pop edi
004aeb53 pop esi
004aeb54 pop ebx
004aeb55 add esp, 8
004aeb58 ret 
004aeb59 cmp byte ptr [esi + 0x803], 0
004aeb60 jne 0x4aeb70
004aeb62 add dword ptr [esi + 0x4c8], 1
004aeb69 mov byte ptr [esi + 0x803], 1
004aeb70 mov ecx, esi
004aeb72 call 0x483ce0
004aeb77 mov ecx, esi
004aeb79 call 0x489660
004aeb7e push ebp
004aeb7f push 0x23a
004aeb84 mov ecx, esi
004aeb86 call 0x487ba0
004aeb8b pop ebp
004aeb8c pop edi
004aeb8d pop esi
004aeb8e pop ebx
004aeb8f add esp, 8
004aeb92 ret 
004aeb93 cmp bx, 0x64
004aeb97 jg 0x4aecff
004aeb9d push 0
004aeb9f mov ecx, edi
004aeba1 call 0x456c80
004aeba6 cmp word ptr [eax], 0xc8
004aebab jl 0x4aecff
004aebb1 push 0
004aebb3 mov ecx, edi
004aebb5 call 0x456c80
004aebba cmp word ptr [eax], 0x12b
004aebbf jg 0x4aecff
004aebc5 cmp dword ptr [esi + 0x754], 0
004aebcc jne 0x4aecff
004aebd2 movzx ecx, word ptr [esi + 0x13c]
004aebd9 cmp cx, 0x12b
004aebde jle 0x4aebef
004aebe0 mov eax, dword ptr [esi + 0x190]
004aebe6 test eax, eax
004aebe8 je 0x4aebef
004aebea cmp eax, 3
004aebed jne 0x4aebfa
004aebef cmp cx, 0x12c
004aebf4 jge 0x4aecff
004aebfa mov ecx, esi
004aebfc call 0x46d950
004aec01 push 0
004aec03 mov ecx, edi
004aec05 call 0x456c80
004aec0a movsx eax, word ptr [eax]
004aec0d add eax, 0xffffff38
004aec12 cmp eax, 0x13
004aec15 ja 0x4aecff
004aec1b movzx eax, byte ptr [eax + 0x4b0dd0]
004aec22 jmp dword ptr [eax*4 + 0x4b0da4]
004aec29 push ebp
004aec2a push 0x258
004aec2f mov ecx, esi
004aec31 call 0x487b60
004aec36 pop ebp
004aec37 pop edi
004aec38 pop esi
004aec39 pop ebx
004aec3a add esp, 8
004aec3d ret 
004aec3e push ebp
004aec3f push 0x259
004aec44 mov ecx, esi
004aec46 call 0x487b60
004aec4b pop ebp
004aec4c pop edi
004aec4d pop esi
004aec4e pop ebx
004aec4f add esp, 8
004aec52 ret 
004aec53 push ebp
004aec54 push 0x25c
004aec59 mov ecx, esi
004aec5b call 0x487b60
004aec60 pop ebp
004aec61 pop edi
004aec62 pop esi
004aec63 pop ebx
004aec64 add esp, 8
004aec67 ret 
004aec68 push ebp
004aec69 push 0x25e
004aec6e mov ecx, esi
004aec70 call 0x487b60
004aec75 pop ebp
004aec76 pop edi
004aec77 pop esi
004aec78 pop ebx
004aec79 add esp, 8
004aec7c ret 
004aec7d push ebp
004aec7e push 0x25f
004aec83 mov ecx, esi
004aec85 call 0x487b60
004aec8a pop ebp
004aec8b pop edi
004aec8c pop esi
004aec8d pop ebx
004aec8e add esp, 8
004aec91 ret 
004aec92 push ebp
004aec93 push 0x260
004aec98 mov ecx, esi
004aec9a call 0x487b60
004aec9f pop ebp
004aeca0 pop edi
004aeca1 pop esi
004aeca2 pop ebx
004aeca3 add esp, 8
004aeca6 ret 
004aeca7 push ebp
004aeca8 push 0x261
004aecad mov ecx, esi
004aecaf call 0x487b60
004aecb4 pop ebp
004aecb5 pop edi
004aecb6 pop esi
004aecb7 pop ebx
004aecb8 add esp, 8
004aecbb ret 
004aecbc push ebp
004aecbd push 0x262
004aecc2 mov ecx, esi
004aecc4 call 0x487b60
004aecc9 pop ebp
004aecca pop edi
004aeccb pop esi
004aeccc pop ebx
004aeccd add esp, 8
004aecd0 ret 
004aecd1 push ebp
004aecd2 push 0x266
004aecd7 mov ecx, esi
004aecd9 call 0x487b60
004aecde pop ebp
004aecdf pop edi
004aece0 pop esi
004aece1 pop ebx
004aece2 add esp, 8
004aece5 ret 
004aece6 push ebp
004aece7 push 0x26b
004aecec mov ecx, esi
004aecee call 0x487b60
004aecf3 pop ebp
004aecf4 pop edi
004aecf5 pop esi
004aecf6 pop ebx
004aecf7 add esp, 8
004aecfa ret 
004aecfb mov ebx, dword ptr [esp + 0x10]
004aecff mov ecx, esi
004aed01 call 0x4878c0
004aed06 test al, al
004aed08 je 0x4b02a9
004aed0e test dword ptr [esi + 0x7c8], 0x4000
004aed18 mov edi, 1
004aed1d je 0x4aee7d
004aed23 cmp byte ptr [esi + 0x6ae], 1
004aed2a jl 0x4aed8e
004aed2c push 0x227
004aed31 mov ecx, esi
004aed33 call 0x489610
004aed38 cmp bx, ax
004aed3b jle 0x4aed59
004aed3d movzx eax, word ptr [esi + 0x13c]
004aed44 cmp ax, 0x1f4
004aed48 jl 0x4aed8e
004aed4a cmp ax, 0x257
004aed4e jg 0x4aed8e
004aed50 cmp byte ptr [esi + 0x802], 0
004aed57 jne 0x4aed8e
004aed59 cmp byte ptr [esi + 0x802], 0
004aed60 jne 0x4aed6f
004aed62 add dword ptr [esi + 0x4c8], edi
004aed68 mov byte ptr [esi + 0x802], 1
004aed6f mov ecx, esi
004aed71 call 0x483ce0
004aed76 movsx ecx, bx
004aed79 push ecx
004aed7a push 0x227
004aed7f mov ecx, esi
004aed81 call 0x487ba0
004aed86 pop ebp
004aed87 pop edi
004aed88 pop esi
004aed89 pop ebx
004aed8a add esp, 8
004aed8d ret 
004aed8e cmp byte ptr [esi + 0x8ba], 0
004aed95 jne 0x4aee09
004aed97 cmp byte ptr [esi + 0x6aa], 1
004aed9e jl 0x4aee09
004aeda0 push 0x222
004aeda5 mov ecx, esi
004aeda7 call 0x489610
004aedac cmp bx, ax
004aedaf jle 0x4aedcd
004aedb1 movzx eax, word ptr [esi + 0x13c]
004aedb8 cmp ax, 0x1f4
004aedbc jl 0x4aee09
004aedbe cmp ax, 0x257
004aedc2 jg 0x4aee09
004aedc4 cmp byte ptr [esi + 0x802], 0
004aedcb jne 0x4aee09
004aedcd cmp byte ptr [esi + 0x802], 0
004aedd4 jne 0x4aede3
004aedd6 add dword ptr [esi + 0x4c8], edi
004aeddc mov byte ptr [esi + 0x802], 1
004aede3 mov ecx, esi
004aede5 call 0x483ce0
004aedea movsx edx, bx
004aeded push edx
004aedee push 0x222
004aedf3 mov ecx, esi
004aedf5 call 0x487ba0
004aedfa pop ebp
004aedfb pop edi
004aedfc mov byte ptr [esi + 0x8ba], 1
004aee03 pop esi
004aee04 pop ebx
004aee05 add esp, 8
004aee08 ret 
004aee09 cmp byte ptr [esi + 0x6aa], 0
004aee10 jne 0x4aee7d
004aee12 cmp byte ptr [esi + 0x6ae], 0
004aee19 jne 0x4aee7d
004aee1b push 0x21d
004aee20 mov ecx, esi
004aee22 call 0x489610
004aee27 cmp bx, ax
004aee2a jle 0x4aee48
004aee2c movzx eax, word ptr [esi + 0x13c]
004aee33 cmp ax, 0x1f4
004aee37 jl 0x4aee7d
004aee39 cmp ax, 0x257
004aee3d jg 0x4aee7d
004aee3f cmp byte ptr [esi + 0x802], 0
004aee46 jne 0x4aee7d
004aee48 cmp byte ptr [esi + 0x802], 0
004aee4f jne 0x4aee5e
004aee51 add dword ptr [esi + 0x4c8], edi
004aee57 mov byte ptr [esi + 0x802], 1
004aee5e mov ecx, esi
004aee60 call 0x483ce0
004aee65 movsx eax, bx
004aee68 push eax
004aee69 push 0x21d
004aee6e mov ecx, esi
004aee70 call 0x487ba0
004aee75 pop ebp
004aee76 pop edi
004aee77 pop esi
004aee78 pop ebx
004aee79 add esp, 8
004aee7c ret 
004aee7d test dword ptr [esi + 0x7c8], 0x2000
004aee87 je 0x4aefd1
004aee8d cmp byte ptr [esi + 0x6ae], 1
004aee94 jl 0x4aeef8
004aee96 push 0x226
004aee9b mov ecx, esi
004aee9d call 0x489610
004aeea2 cmp bx, ax
004aeea5 jle 0x4aeec3
004aeea7 movzx eax, word ptr [esi + 0x13c]
004aeeae cmp ax, 0x1f4
004aeeb2 jl 0x4aeef8
004aeeb4 cmp ax, 0x257
004aeeb8 jg 0x4aeef8
004aeeba cmp byte ptr [esi + 0x802], 0
004aeec1 jne 0x4aeef8
004aeec3 cmp byte ptr [esi + 0x802], 0
004aeeca jne 0x4aeed9
004aeecc add dword ptr [esi + 0x4c8], edi
004aeed2 mov byte ptr [esi + 0x802], 1
004aeed9 mov ecx, esi
004aeedb call 0x483ce0
004aeee0 movsx ecx, bx
004aeee3 push ecx
004aeee4 push 0x226
004aeee9 mov ecx, esi
004aeeeb call 0x487ba0
004aeef0 pop ebp
004aeef1 pop edi
004aeef2 pop esi
004aeef3 pop ebx
004aeef4 add esp, 8
004aeef7 ret 
004aeef8 cmp byte ptr [esi + 0x8ba], 0
004aeeff jne 0x4aef5d
004aef01 cmp byte ptr [esi + 0x6aa], 1
004aef08 jl 0x4aef5d
004aef0a push 0x221
004aef0f mov ecx, esi
004aef11 call 0x489610
004aef16 cmp bx, ax
004aef19 jle 0x4aef37
004aef1b movzx eax, word ptr [esi + 0x13c]
004aef22 cmp ax, 0x1f4
004aef26 jl 0x4aef5d
004aef28 cmp ax, 0x257
004aef2c jg 0x4aef5d
004aef2e cmp byte ptr [esi + 0x802], 0
004aef35 jne 0x4aef5d
004aef37 cmp byte ptr [esi + 0x802], 0
004aef3e jne 0x4aef4d
004aef40 add dword ptr [esi + 0x4c8], edi
004aef46 mov byte ptr [esi + 0x802], 1
004aef4d mov ecx, esi
004aef4f call 0x483ce0
004aef54 movsx edx, bx
004aef57 push edx
004aef58 jmp 0x4afca2
004aef5d cmp byte ptr [esi + 0x6aa], 0
004aef64 jne 0x4aefd1
004aef66 cmp byte ptr [esi + 0x6ae], 0
004aef6d jne 0x4aefd1
004aef6f push 0x21c
004aef74 mov ecx, esi
004aef76 call 0x489610
004aef7b cmp bx, ax
004aef7e jle 0x4aef9c
004aef80 movzx eax, word ptr [esi + 0x13c]
004aef87 cmp ax, 0x1f4
004aef8b jl 0x4aefd1
004aef8d cmp ax, 0x257
004aef91 jg 0x4aefd1
004aef93 cmp byte ptr [esi + 0x802], 0
004aef9a jne 0x4aefd1
004aef9c cmp byte ptr [esi + 0x802], 0
004aefa3 jne 0x4aefb2
004aefa5 add dword ptr [esi + 0x4c8], edi
004aefab mov byte ptr [esi + 0x802], 1
004aefb2 mov ecx, esi
004aefb4 call 0x483ce0
004aefb9 movsx eax, bx
004aefbc push eax
004aefbd push 0x21c
004aefc2 mov ecx, esi
004aefc4 call 0x487ba0
004aefc9 pop ebp
004aefca pop edi
004aefcb pop esi
004aefcc pop ebx
004aefcd add esp, 8
004aefd0 ret 
004aefd1 test dword ptr [esi + 0x7c8], 0x400
004aefdb je 0x4af119
004aefe1 cmp byte ptr [esi + 0x6af], 1
004aefe8 jl 0x4af04c
004aefea push 0x23b
004aefef mov ecx, esi
004aeff1 call 0x489610
004aeff6 cmp bx, ax
004aeff9 jle 0x4af017
004aeffb movzx eax, word ptr [esi + 0x13c]
004af002 cmp ax, 0x1f4
004af006 jl 0x4af04c
004af008 cmp ax, 0x257
004af00c jg 0x4af04c
004af00e cmp byte ptr [esi + 0x803], 0
004af015 jne 0x4af04c
004af017 cmp byte ptr [esi + 0x803], 0
004af01e jne 0x4af02d
004af020 add dword ptr [esi + 0x4c8], edi
004af026 mov byte ptr [esi + 0x803], 1
004af02d mov ecx, esi
004af02f call 0x483ce0
004af034 movsx ecx, bx
004af037 push ecx
004af038 push 0x23b
004af03d mov ecx, esi
004af03f call 0x487ba0
004af044 pop ebp
004af045 pop edi
004af046 pop esi
004af047 pop ebx
004af048 add esp, 8
004af04b ret 
004af04c cmp byte ptr [esi + 0x6ab], 1
004af053 jl 0x4af0b7
004af055 push 0x236
004af05a mov ecx, esi
004af05c call 0x489610
004af061 cmp bx, ax
004af064 jle 0x4af082
004af066 movzx eax, word ptr [esi + 0x13c]
004af06d cmp ax, 0x1f4
004af071 jl 0x4af0b7
004af073 cmp ax, 0x257
004af077 jg 0x4af0b7
004af079 cmp byte ptr [esi + 0x803], 0
004af080 jne 0x4af0b7
004af082 cmp byte ptr [esi + 0x803], 0
004af089 jne 0x4af098
004af08b add dword ptr [esi + 0x4c8], edi
004af091 mov byte ptr [esi + 0x803], 1
004af098 mov ecx, esi
004af09a call 0x483ce0
004af09f movsx edx, bx
004af0a2 push edx
004af0a3 push 0x236
004af0a8 mov ecx, esi
004af0aa call 0x487ba0
004af0af pop ebp
004af0b0 pop edi
004af0b1 pop esi
004af0b2 pop ebx
004af0b3 add esp, 8
004af0b6 ret 
004af0b7 push 0x231
004af0bc mov ecx, esi
004af0be call 0x489610
004af0c3 cmp bx, ax
004af0c6 jle 0x4af0e4
004af0c8 movzx eax, word ptr [esi + 0x13c]
004af0cf cmp ax, 0x1f4
004af0d3 jl 0x4af119
004af0d5 cmp ax, 0x257
004af0d9 jg 0x4af119
004af0db cmp byte ptr [esi + 0x803], 0
004af0e2 jne 0x4af119
004af0e4 cmp byte ptr [esi + 0x803], 0
004af0eb jne 0x4af0fa
004af0ed add dword ptr [esi + 0x4c8], edi
004af0f3 mov byte ptr [esi + 0x803], 1
004af0fa mov ecx, esi
004af0fc call 0x483ce0
004af101 movsx eax, bx
004af104 push eax
004af105 push 0x231
004af10a mov ecx, esi
004af10c call 0x487ba0
004af111 pop ebp
004af112 pop edi
004af113 pop esi
004af114 pop ebx
004af115 add esp, 8
004af118 ret 
004af119 test dword ptr [esi + 0x7c8], 0x200
004af123 je 0x4af261
004af129 cmp byte ptr [esi + 0x6af], 1
004af130 jl 0x4af194
004af132 push 0x23a
004af137 mov ecx, esi
004af139 call 0x489610
004af13e cmp bx, ax
004af141 jle 0x4af15f
004af143 movzx eax, word ptr [esi + 0x13c]
004af14a cmp ax, 0x1f4
004af14e jl 0x4af194
004af150 cmp ax, 0x257
004af154 jg 0x4af194
004af156 cmp byte ptr [esi + 0x803], 0
004af15d jne 0x4af194
004af15f cmp byte ptr [esi + 0x803], 0
004af166 jne 0x4af175
004af168 add dword ptr [esi + 0x4c8], edi
004af16e mov byte ptr [esi + 0x803], 1
004af175 mov ecx, esi
004af177 call 0x483ce0
004af17c movsx ecx, bx
004af17f push ecx
004af180 push 0x23a
004af185 mov ecx, esi
004af187 call 0x487ba0
004af18c pop ebp
004af18d pop edi
004af18e pop esi
004af18f pop ebx
004af190 add esp, 8
004af193 ret 
004af194 cmp byte ptr [esi + 0x6ab], 1
004af19b jl 0x4af1ff
004af19d push 0x235
004af1a2 mov ecx, esi
004af1a4 call 0x489610
004af1a9 cmp bx, ax
004af1ac jle 0x4af1ca
004af1ae movzx eax, word ptr [esi + 0x13c]
004af1b5 cmp ax, 0x1f4
004af1b9 jl 0x4af1ff
004af1bb cmp ax, 0x257
004af1bf jg 0x4af1ff
004af1c1 cmp byte ptr [esi + 0x803], 0
004af1c8 jne 0x4af1ff
004af1ca cmp byte ptr [esi + 0x803], 0
004af1d1 jne 0x4af1e0
004af1d3 add dword ptr [esi + 0x4c8], edi
004af1d9 mov byte ptr [esi + 0x803], 1
004af1e0 mov ecx, esi
004af1e2 call 0x483ce0
004af1e7 movsx edx, bx
004af1ea push edx
004af1eb push 0x235
004af1f0 mov ecx, esi
004af1f2 call 0x487ba0
004af1f7 pop ebp
004af1f8 pop edi
004af1f9 pop esi
004af1fa pop ebx
004af1fb add esp, 8
004af1fe ret 
004af1ff push 0x230
004af204 mov ecx, esi
004af206 call 0x489610
004af20b cmp bx, ax
004af20e jle 0x4af22c
004af210 movzx eax, word ptr [esi + 0x13c]
004af217 cmp ax, 0x1f4
004af21b jl 0x4af261
004af21d cmp ax, 0x257
004af221 jg 0x4af261
004af223 cmp byte ptr [esi + 0x803], 0
004af22a jne 0x4af261
004af22c cmp byte ptr [esi + 0x803], 0
004af233 jne 0x4af242
004af235 add dword ptr [esi + 0x4c8], edi
004af23b mov byte ptr [esi + 0x803], 1
004af242 mov ecx, esi
004af244 call 0x483ce0
004af249 movsx eax, bx
004af24c push eax
004af24d push 0x230
004af252 mov ecx, esi
004af254 call 0x487ba0
004af259 pop ebp
004af25a pop edi
004af25b pop esi
004af25c pop ebx
004af25d add esp, 8
004af260 ret 
004af261 test byte ptr [esi + 0x7c8], 0x40
004af268 je 0x4af3a6
004af26e cmp byte ptr [esi + 0x6ad], 1
004af275 jl 0x4af2d9
004af277 push 0x213
004af27c mov ecx, esi
004af27e call 0x489610
004af283 cmp bx, ax
004af286 jle 0x4af2a4
004af288 movzx eax, word ptr [esi + 0x13c]
004af28f cmp ax, 0x1f4
004af293 jl 0x4af2d9
004af295 cmp ax, 0x257
004af299 jg 0x4af2d9
004af29b cmp byte ptr [esi + 0x801], 0
004af2a2 jne 0x4af2d9
004af2a4 cmp byte ptr [esi + 0x801], 0
004af2ab jne 0x4af2ba
004af2ad add dword ptr [esi + 0x4c8], edi
004af2b3 mov byte ptr [esi + 0x801], 1
004af2ba mov ecx, esi
004af2bc call 0x483ce0
004af2c1 movsx ecx, bx
004af2c4 push ecx
004af2c5 push 0x213
004af2ca mov ecx, esi
004af2cc call 0x487ba0
004af2d1 pop ebp
004af2d2 pop edi
004af2d3 pop esi
004af2d4 pop ebx
004af2d5 add esp, 8
004af2d8 ret 
004af2d9 cmp byte ptr [esi + 0x6a9], 1
004af2e0 jl 0x4af344
004af2e2 push 0x20e
004af2e7 mov ecx, esi
004af2e9 call 0x489610
004af2ee cmp bx, ax
004af2f1 jle 0x4af30f
004af2f3 movzx eax, word ptr [esi + 0x13c]
004af2fa cmp ax, 0x1f4
004af2fe jl 0x4af344
004af300 cmp ax, 0x257
004af304 jg 0x4af344
004af306 cmp byte ptr [esi + 0x801], 0
004af30d jne 0x4af344
004af30f cmp byte ptr [esi + 0x801], 0
004af316 jne 0x4af325
004af318 add dword ptr [esi + 0x4c8], edi
004af31e mov byte ptr [esi + 0x801], 1
004af325 mov ecx, esi
004af327 call 0x483ce0
004af32c movsx edx, bx
004af32f push edx
004af330 push 0x20e
004af335 mov ecx, esi
004af337 call 0x487ba0
004af33c pop ebp
004af33d pop edi
004af33e pop esi
004af33f pop ebx
004af340 add esp, 8
004af343 ret 
004af344 push 0x209
004af349 mov ecx, esi
004af34b call 0x489610
004af350 cmp bx, ax
004af353 jle 0x4af371
004af355 movzx eax, word ptr [esi + 0x13c]
004af35c cmp ax, 0x1f4
004af360 jl 0x4af3a6
004af362 cmp ax, 0x257
004af366 jg 0x4af3a6
004af368 cmp byte ptr [esi + 0x801], 0
004af36f jne 0x4af3a6
004af371 cmp byte ptr [esi + 0x801], 0
004af378 jne 0x4af387
004af37a add dword ptr [esi + 0x4c8], edi
004af380 mov byte ptr [esi + 0x801], 1
004af387 mov ecx, esi
004af389 call 0x483ce0
004af38e movsx eax, bx
004af391 push eax
004af392 push 0x209
004af397 mov ecx, esi
004af399 call 0x487ba0
004af39e pop ebp
004af39f pop edi
004af3a0 pop esi
004af3a1 pop ebx
004af3a2 add esp, 8
004af3a5 ret 
004af3a6 test byte ptr [esi + 0x7c8], 0x20
004af3ad je 0x4af4eb
004af3b3 cmp byte ptr [esi + 0x6ad], 1
004af3ba jl 0x4af41e
004af3bc push 0x212
004af3c1 mov ecx, esi
004af3c3 call 0x489610
004af3c8 cmp bx, ax
004af3cb jle 0x4af3e9
004af3cd movzx eax, word ptr [esi + 0x13c]
004af3d4 cmp ax, 0x1f4
004af3d8 jl 0x4af41e
004af3da cmp ax, 0x257
004af3de jg 0x4af41e
004af3e0 cmp byte ptr [esi + 0x801], 0
004af3e7 jne 0x4af41e
004af3e9 cmp byte ptr [esi + 0x801], 0
004af3f0 jne 0x4af3ff
004af3f2 add dword ptr [esi + 0x4c8], edi
004af3f8 mov byte ptr [esi + 0x801], 1
004af3ff mov ecx, esi
004af401 call 0x483ce0
004af406 movsx ecx, bx
004af409 push ecx
004af40a push 0x212
004af40f mov ecx, esi
004af411 call 0x487ba0
004af416 pop ebp
004af417 pop edi
004af418 pop esi
004af419 pop ebx
004af41a add esp, 8
004af41d ret 
004af41e cmp byte ptr [esi + 0x6a9], 1
004af425 jl 0x4af489
004af427 push 0x20d
004af42c mov ecx, esi
004af42e call 0x489610
004af433 cmp bx, ax
004af436 jle 0x4af454
004af438 movzx eax, word ptr [esi + 0x13c]
004af43f cmp ax, 0x1f4
004af443 jl 0x4af489
004af445 cmp ax, 0x257
004af449 jg 0x4af489
004af44b cmp byte ptr [esi + 0x801], 0
004af452 jne 0x4af489
004af454 cmp byte ptr [esi + 0x801], 0
004af45b jne 0x4af46a
004af45d add dword ptr [esi + 0x4c8], edi
004af463 mov byte ptr [esi + 0x801], 1
004af46a mov ecx, esi
004af46c call 0x483ce0
004af471 movsx edx, bx
004af474 push edx
004af475 push 0x20d
004af47a mov ecx, esi
004af47c call 0x487ba0
004af481 pop ebp
004af482 pop edi
004af483 pop esi
004af484 pop ebx
004af485 add esp, 8
004af488 ret 
004af489 push 0x208
004af48e mov ecx, esi
004af490 call 0x489610
004af495 cmp bx, ax
004af498 jle 0x4af4b6
004af49a movzx eax, word ptr [esi + 0x13c]
004af4a1 cmp ax, 0x1f4
004af4a5 jl 0x4af4eb
004af4a7 cmp ax, 0x257
004af4ab jg 0x4af4eb
004af4ad cmp byte ptr [esi + 0x801], 0
004af4b4 jne 0x4af4eb
004af4b6 cmp byte ptr [esi + 0x801], 0
004af4bd jne 0x4af4cc
004af4bf add dword ptr [esi + 0x4c8], edi
004af4c5 mov byte ptr [esi + 0x801], 1
004af4cc mov ecx, esi
004af4ce call 0x483ce0
004af4d3 movsx eax, bx
004af4d6 push eax
004af4d7 push 0x208
004af4dc mov ecx, esi
004af4de call 0x487ba0
004af4e3 pop ebp
004af4e4 pop edi
004af4e5 pop esi
004af4e6 pop ebx
004af4e7 add esp, 8
004af4ea ret 
004af4eb test byte ptr [esi + 0x7c8], 4
004af4f2 je 0x4af630
004af4f8 cmp byte ptr [esi + 0x6ac], 1
004af4ff jl 0x4af563
004af501 push 0x1ff
004af506 mov ecx, esi
004af508 call 0x489610
004af50d cmp bx, ax
004af510 jle 0x4af52e
004af512 movzx eax, word ptr [esi + 0x13c]
004af519 cmp ax, 0x1f4
004af51d jl 0x4af563
004af51f cmp ax, 0x257
004af523 jg 0x4af563
004af525 cmp byte ptr [esi + 0x800], 0
004af52c jne 0x4af563
004af52e cmp byte ptr [esi + 0x800], 0
004af535 jne 0x4af544
004af537 add dword ptr [esi + 0x4c8], edi
004af53d mov byte ptr [esi + 0x800], 1
004af544 mov ecx, esi
004af546 call 0x483ce0
004af54b movsx ecx, bx
004af54e push ecx
004af54f push 0x1ff
004af554 mov ecx, esi
004af556 call 0x487ba0
004af55b pop ebp
004af55c pop edi
004af55d pop esi
004af55e pop ebx
004af55f add esp, 8
004af562 ret 
004af563 cmp byte ptr [esi + 0x6a8], 1
004af56a jl 0x4af5ce
004af56c push 0x1fa
004af571 mov ecx, esi
004af573 call 0x489610
004af578 cmp bx, ax
004af57b jle 0x4af599
004af57d movzx eax, word ptr [esi + 0x13c]
004af584 cmp ax, 0x1f4
004af588 jl 0x4af5ce
004af58a cmp ax, 0x257
004af58e jg 0x4af5ce
004af590 cmp byte ptr [esi + 0x800], 0
004af597 jne 0x4af5ce
004af599 cmp byte ptr [esi + 0x800], 0
004af5a0 jne 0x4af5af
004af5a2 add dword ptr [esi + 0x4c8], edi
004af5a8 mov byte ptr [esi + 0x800], 1
004af5af mov ecx, esi
004af5b1 call 0x483ce0
004af5b6 movsx edx, bx
004af5b9 push edx
004af5ba push 0x1fa
004af5bf mov ecx, esi
004af5c1 call 0x487ba0
004af5c6 pop ebp
004af5c7 pop edi
004af5c8 pop esi
004af5c9 pop ebx
004af5ca add esp, 8
004af5cd ret 
004af5ce push 0x1f4
004af5d3 mov ecx, esi
004af5d5 call 0x489610
004af5da cmp bx, ax
004af5dd jle 0x4af5fb
004af5df movzx eax, word ptr [esi + 0x13c]
004af5e6 cmp ax, 0x1f4
004af5ea jl 0x4af630
004af5ec cmp ax, 0x257
004af5f0 jg 0x4af630
004af5f2 cmp byte ptr [esi + 0x800], 0
004af5f9 jne 0x4af630
004af5fb cmp byte ptr [esi + 0x800], 0
004af602 jne 0x4af611
004af604 add dword ptr [esi + 0x4c8], edi
004af60a mov byte ptr [esi + 0x800], 1
004af611 mov ecx, esi
004af613 call 0x483ce0
004af618 movsx eax, bx
004af61b push eax
004af61c push 0x1f5
004af621 mov ecx, esi
004af623 call 0x487ba0
004af628 pop ebp
004af629 pop edi
004af62a pop esi
004af62b pop ebx
004af62c add esp, 8
004af62f ret 
004af630 test byte ptr [esi + 0x7c8], 2
004af637 je 0x4b02a9
004af63d cmp byte ptr [esi + 0x6ac], 1
004af644 jl 0x4af6a8
004af646 push 0x1fe
004af64b mov ecx, esi
004af64d call 0x489610
004af652 cmp bx, ax
004af655 jle 0x4af673
004af657 movzx eax, word ptr [esi + 0x13c]
004af65e cmp ax, 0x1f4
004af662 jl 0x4af6a8
004af664 cmp ax, 0x257
004af668 jg 0x4af6a8
004af66a cmp byte ptr [esi + 0x800], 0
004af671 jne 0x4af6a8
004af673 cmp byte ptr [esi + 0x800], 0
004af67a jne 0x4af689
004af67c add dword ptr [esi + 0x4c8], edi
004af682 mov byte ptr [esi + 0x800], 1
004af689 mov ecx, esi
004af68b call 0x483ce0
004af690 movsx ecx, bx
004af693 push ecx
004af694 push 0x1fe
004af699 mov ecx, esi
004af69b call 0x487ba0
004af6a0 pop ebp
004af6a1 pop edi
004af6a2 pop esi
004af6a3 pop ebx
004af6a4 add esp, 8
004af6a7 ret 
004af6a8 cmp byte ptr [esi + 0x6a8], 1
004af6af jl 0x4af713
004af6b1 push 0x1f9
004af6b6 mov ecx, esi
004af6b8 call 0x489610
004af6bd cmp bx, ax
004af6c0 jle 0x4af6de
004af6c2 movzx eax, word ptr [esi + 0x13c]
004af6c9 cmp ax, 0x1f4
004af6cd jl 0x4af713
004af6cf cmp ax, 0x257
004af6d3 jg 0x4af713
004af6d5 cmp byte ptr [esi + 0x800], 0
004af6dc jne 0x4af713
004af6de cmp byte ptr [esi + 0x800], 0
004af6e5 jne 0x4af6f4
004af6e7 add dword ptr [esi + 0x4c8], edi
004af6ed mov byte ptr [esi + 0x800], 1
004af6f4 mov ecx, esi
004af6f6 call 0x483ce0
004af6fb movsx edx, bx
004af6fe push edx
004af6ff push 0x1f9
004af704 mov ecx, esi
004af706 call 0x487ba0
004af70b pop ebp
004af70c pop edi
004af70d pop esi
004af70e pop ebx
004af70f add esp, 8
004af712 ret 
004af713 push 0x1f4
004af718 mov ecx, esi
004af71a call 0x489610
004af71f cmp bx, ax
004af722 jle 0x4af74c
004af724 movzx eax, word ptr [esi + 0x13c]
004af72b cmp ax, 0x1f4
004af72f jl 0x4b02a9
004af735 cmp ax, 0x257
004af739 jg 0x4b02a9
004af73f cmp byte ptr [esi + 0x800], 0
004af746 jne 0x4b02a9
004af74c cmp byte ptr [esi + 0x800], 0
004af753 jne 0x4af762
004af755 add dword ptr [esi + 0x4c8], edi
004af75b mov byte ptr [esi + 0x800], 1
004af762 mov ecx, esi
004af764 call 0x483ce0
004af769 movsx eax, bx
004af76c push eax
004af76d push 0x1f4
004af772 mov ecx, esi
004af774 call 0x487ba0
004af779 pop ebp
004af77a pop edi
004af77b pop esi
004af77c pop ebx
004af77d add esp, 8
004af780 ret 
004af781 test eax, eax
004af783 jbe 0x4af78a
004af785 cmp eax, 3
004af788 jb 0x4af797
004af78a cmp dword ptr [esi + 0x790], 0
004af791 jbe 0x4afb1b
004af797 push 0
004af799 mov ecx, esi
004af79b call 0x468e80
004af7a0 test al, al
004af7a2 je 0x4afb1b
004af7a8 cmp byte ptr [esi + 0x836], 0
004af7af jne 0x4afb1b
004af7b5 lea edi, [esi + 0x5e8]
004af7bb push 0
004af7bd mov ecx, edi
004af7bf call 0x456c80
004af7c4 cmp word ptr [eax], 0x64
004af7c8 jl 0x4afa33
004af7ce push 0
004af7d0 mov ecx, edi
004af7d2 call 0x456c80
004af7d7 cmp word ptr [eax], 0xc7
004af7dc jg 0x4afa33
004af7e2 mov ebx, dword ptr [esp + 0x10]
004af7e6 cmp bx, 0x32
004af7ea jg 0x4afa37
004af7f0 movzx ecx, word ptr [esi + 0x13c]
004af7f7 cmp cx, 0x12b
004af7fc jle 0x4af80d
004af7fe mov eax, dword ptr [esi + 0x190]
004af804 cmp eax, 3
004af807 je 0x4af80d
004af809 test eax, eax
004af80b jne 0x4af818
004af80d cmp cx, 0x12c
004af812 jge 0x4afa37
004af818 push 0
004af81a mov ecx, edi
004af81c call 0x456c80
004af821 movsx eax, word ptr [eax]
004af824 add eax, -0x64
004af827 cmp eax, 0xb
004af82a ja 0x4afa37
004af830 jmp dword ptr [eax*4 + 0x4b0de4]
004af837 cmp byte ptr [esi + 0x800], 0
004af83e jne 0x4af84e
004af840 add dword ptr [esi + 0x4c8], 1
004af847 mov byte ptr [esi + 0x800], 1
004af84e mov ecx, esi
004af850 call 0x483ce0
004af855 mov ecx, esi
004af857 call 0x489660
004af85c movsx ecx, bx
004af85f push ecx
004af860 push 0x1f6
004af865 mov ecx, esi
004af867 call 0x487ba0
004af86c pop ebp
004af86d pop edi
004af86e pop esi
004af86f pop ebx
004af870 add esp, 8
004af873 ret 
004af874 cmp byte ptr [esi + 0x801], 0
004af87b jne 0x4af88b
004af87d add dword ptr [esi + 0x4c8], 1
004af884 mov byte ptr [esi + 0x801], 1
004af88b mov ecx, esi
004af88d call 0x483ce0
004af892 mov ecx, esi
004af894 call 0x489660
004af899 movsx edx, bx
004af89c push edx
004af89d push 0x20a
004af8a2 mov ecx, esi
004af8a4 call 0x487ba0
004af8a9 pop ebp
004af8aa pop edi
004af8ab pop esi
004af8ac pop ebx
004af8ad add esp, 8
004af8b0 ret 
004af8b1 cmp byte ptr [esi + 0x802], 0
004af8b8 jne 0x4af8c8
004af8ba add dword ptr [esi + 0x4c8], 1
004af8c1 mov byte ptr [esi + 0x802], 1
004af8c8 mov ecx, esi
004af8ca call 0x483ce0
004af8cf mov ecx, esi
004af8d1 call 0x489660
004af8d6 movsx eax, bx
004af8d9 push eax
004af8da push 0x21c
004af8df mov ecx, esi
004af8e1 call 0x487ba0
004af8e6 pop ebp
004af8e7 pop edi
004af8e8 pop esi
004af8e9 pop ebx
004af8ea add esp, 8
004af8ed ret 
004af8ee cmp byte ptr [esi + 0x800], 0
004af8f5 jne 0x4af905
004af8f7 add dword ptr [esi + 0x4c8], 1
004af8fe mov byte ptr [esi + 0x800], 1
004af905 mov ecx, esi
004af907 call 0x483ce0
004af90c mov ecx, esi
004af90e call 0x489660
004af913 movsx ecx, bx
004af916 push ecx
004af917 push 0x1fb
004af91c mov ecx, esi
004af91e call 0x487ba0
004af923 pop ebp
004af924 pop edi
004af925 pop esi
004af926 pop ebx
004af927 add esp, 8
004af92a ret 
004af92b cmp byte ptr [esi + 0x801], 0
004af932 jne 0x4af942
004af934 add dword ptr [esi + 0x4c8], 1
004af93b mov byte ptr [esi + 0x801], 1
004af942 mov ecx, esi
004af944 call 0x483ce0
004af949 mov ecx, esi
004af94b call 0x489660
004af950 movsx edx, bx
004af953 push edx
004af954 push 0x20f
004af959 mov ecx, esi
004af95b call 0x487ba0
004af960 pop ebp
004af961 pop edi
004af962 pop esi
004af963 pop ebx
004af964 add esp, 8
004af967 ret 
004af968 cmp byte ptr [esi + 0x8ba], 0
004af96f jne 0x4afa37
004af975 cmp byte ptr [esi + 0x802], 0
004af97c jne 0x4af98c
004af97e add dword ptr [esi + 0x4c8], 1
004af985 mov byte ptr [esi + 0x802], 1
004af98c mov ecx, esi
004af98e call 0x483ce0
004af993 mov ecx, esi
004af995 mov byte ptr [esi + 0x8ba], 1
004af99c call 0x489660
004af9a1 movsx eax, bx
004af9a4 push eax
004af9a5 push 0x221
004af9aa mov ecx, esi
004af9ac call 0x487ba0
004af9b1 pop ebp
004af9b2 pop edi
004af9b3 pop esi
004af9b4 pop ebx
004af9b5 add esp, 8
004af9b8 ret 
004af9b9 cmp byte ptr [esi + 0x800], 0
004af9c0 jne 0x4af9d0
004af9c2 add dword ptr [esi + 0x4c8], 1
004af9c9 mov byte ptr [esi + 0x800], 1
004af9d0 mov ecx, esi
004af9d2 call 0x483ce0
004af9d7 mov ecx, esi
004af9d9 call 0x489660
004af9de movsx ecx, bx
004af9e1 push ecx
004af9e2 push 0x200
004af9e7 mov ecx, esi
004af9e9 call 0x487ba0
004af9ee pop ebp
004af9ef pop edi
004af9f0 pop esi
004af9f1 pop ebx
004af9f2 add esp, 8
004af9f5 ret 
004af9f6 cmp byte ptr [esi + 0x803], 0
004af9fd jne 0x4afa0d
004af9ff add dword ptr [esi + 0x4c8], 1
004afa06 mov byte ptr [esi + 0x803], 1
004afa0d mov ecx, esi
004afa0f call 0x483ce0
004afa14 mov ecx, esi
004afa16 call 0x489660
004afa1b movsx edx, bx
004afa1e push edx
004afa1f push 0x23c
004afa24 mov ecx, esi
004afa26 call 0x487ba0
004afa2b pop ebp
004afa2c pop edi
004afa2d pop esi
004afa2e pop ebx
004afa2f add esp, 8
004afa32 ret 
004afa33 mov ebx, dword ptr [esp + 0x10]
004afa37 cmp bx, 0x64
004afa3b jg 0x4afb1f
004afa41 push 0
004afa43 mov ecx, edi
004afa45 call 0x456c80
004afa4a cmp word ptr [eax], 0xc8
004afa4f jl 0x4afb1f
004afa55 push 0
004afa57 mov ecx, edi
004afa59 call 0x456c80
004afa5e cmp word ptr [eax], 0x12b
004afa63 jg 0x4afb1f
004afa69 cmp dword ptr [esi + 0x754], 0
004afa70 jne 0x4afb1f
004afa76 movzx ecx, word ptr [esi + 0x13c]
004afa7d cmp cx, 0x12b
004afa82 jle 0x4afa93
004afa84 mov eax, dword ptr [esi + 0x190]
004afa8a test eax, eax
004afa8c je 0x4afa93
004afa8e cmp eax, 3
004afa91 jne 0x4afa9e
004afa93 cmp cx, 0x12c
004afa98 jge 0x4afb1f
004afa9e push 0
004afaa0 mov ecx, edi
004afaa2 call 0x456c80
004afaa7 movsx eax, word ptr [eax]
004afaaa add eax, 0xffffff38
004afaaf cmp eax, 8
004afab2 ja 0x4afb1f
004afab4 jmp dword ptr [eax*4 + 0x4b0e14]
004afabb movsx eax, bx
004afabe push eax
004afabf push 0x28a
004afac4 mov ecx, esi
004afac6 call 0x487b60
004afacb pop ebp
004afacc pop edi
004afacd pop esi
004aface pop ebx
004afacf add esp, 8
004afad2 ret 
004afad3 movsx ecx, bx
004afad6 push ecx
004afad7 push 0x28b
004afadc mov ecx, esi
004afade call 0x487b60
004afae3 pop ebp
004afae4 pop edi
004afae5 pop esi
004afae6 pop ebx
004afae7 add esp, 8
004afaea ret 
004afaeb movsx edx, bx
004afaee push edx
004afaef push 0x291
004afaf4 mov ecx, esi
004afaf6 call 0x487b60
004afafb pop ebp
004afafc pop edi
004afafd pop esi
004afafe pop ebx
004afaff add esp, 8
004afb02 ret 
004afb03 movsx eax, bx
004afb06 push eax
004afb07 push 0x292
004afb0c mov ecx, esi
004afb0e call 0x487b60
004afb13 pop ebp
004afb14 pop edi
004afb15 pop esi
004afb16 pop ebx
004afb17 add esp, 8
004afb1a ret 
004afb1b mov ebx, dword ptr [esp + 0x10]
004afb1f mov ecx, esi
004afb21 call 0x4878c0
004afb26 test al, al
004afb28 je 0x4b02a9
004afb2e test dword ptr [esi + 0x7c8], 0x4000
004afb38 mov edi, 1
004afb3d je 0x4afc32
004afb43 cmp byte ptr [esi + 0x8ba], 0
004afb4a jne 0x4afbbe
004afb4c cmp byte ptr [esi + 0x6aa], 1
004afb53 jl 0x4afbbe
004afb55 push 0x222
004afb5a mov ecx, esi
004afb5c call 0x489610
004afb61 cmp bx, ax
004afb64 jle 0x4afb82
004afb66 movzx eax, word ptr [esi + 0x13c]
004afb6d cmp ax, 0x1f4
004afb71 jl 0x4afbbe
004afb73 cmp ax, 0x257
004afb77 jg 0x4afbbe
004afb79 cmp byte ptr [esi + 0x802], 0
004afb80 jne 0x4afbbe
004afb82 cmp byte ptr [esi + 0x802], 0
004afb89 jne 0x4afb98
004afb8b add dword ptr [esi + 0x4c8], edi
004afb91 mov byte ptr [esi + 0x802], 1
004afb98 mov ecx, esi
004afb9a call 0x483ce0
004afb9f movsx ecx, bx
004afba2 push ecx
004afba3 push 0x222
004afba8 mov ecx, esi
004afbaa call 0x487ba0
004afbaf pop ebp
004afbb0 pop edi
004afbb1 mov byte ptr [esi + 0x8ba], 1
004afbb8 pop esi
004afbb9 pop ebx
004afbba add esp, 8
004afbbd ret 
004afbbe cmp byte ptr [esi + 0x6aa], 0
004afbc5 jne 0x4afc32
004afbc7 cmp byte ptr [esi + 0x6ae], 0
004afbce jne 0x4afc32
004afbd0 push 0x21d
004afbd5 mov ecx, esi
004afbd7 call 0x489610
004afbdc cmp bx, ax
004afbdf jle 0x4afbfd
004afbe1 movzx eax, word ptr [esi + 0x13c]
004afbe8 cmp ax, 0x1f4
004afbec jl 0x4afc32
004afbee cmp ax, 0x257
004afbf2 jg 0x4afc32
004afbf4 cmp byte ptr [esi + 0x802], 0
004afbfb jne 0x4afc32
004afbfd cmp byte ptr [esi + 0x802], 0
004afc04 jne 0x4afc13
004afc06 add dword ptr [esi + 0x4c8], edi
004afc0c mov byte ptr [esi + 0x802], 1
004afc13 mov ecx, esi
004afc15 call 0x483ce0
004afc1a movsx edx, bx
004afc1d push edx
004afc1e push 0x21d
004afc23 mov ecx, esi
004afc25 call 0x487ba0
004afc2a pop ebp
004afc2b pop edi
004afc2c pop esi
004afc2d pop ebx
004afc2e add esp, 8
004afc31 ret 
004afc32 test dword ptr [esi + 0x7c8], 0x2000
004afc3c je 0x4afd31
004afc42 cmp byte ptr [esi + 0x8ba], 0
004afc49 jne 0x4afcbd
004afc4b cmp byte ptr [esi + 0x6aa], 1
004afc52 jl 0x4afcbd
004afc54 push 0x221
004afc59 mov ecx, esi
004afc5b call 0x489610
004afc60 cmp bx, ax
004afc63 jle 0x4afc81
004afc65 movzx eax, word ptr [esi + 0x13c]
004afc6c cmp ax, 0x1f4
004afc70 jl 0x4afcbd
004afc72 cmp ax, 0x257
004afc76 jg 0x4afcbd
004afc78 cmp byte ptr [esi + 0x802], 0
004afc7f jne 0x4afcbd
004afc81 cmp byte ptr [esi + 0x802], 0
004afc88 jne 0x4afc97
004afc8a add dword ptr [esi + 0x4c8], edi
004afc90 mov byte ptr [esi + 0x802], 1
004afc97 mov ecx, esi
004afc99 call 0x483ce0
004afc9e movsx eax, bx
004afca1 push eax
004afca2 push 0x221
004afca7 mov ecx, esi
004afca9 call 0x487ba0
004afcae pop ebp
004afcaf pop edi
004afcb0 mov byte ptr [esi + 0x8ba], 1
004afcb7 pop esi
004afcb8 pop ebx
004afcb9 add esp, 8
004afcbc ret 
004afcbd cmp byte ptr [esi + 0x6aa], 0
004afcc4 jne 0x4afd31
004afcc6 cmp byte ptr [esi + 0x6ae], 0
004afccd jne 0x4afd31
004afccf push 0x21c
004afcd4 mov ecx, esi
004afcd6 call 0x489610
004afcdb cmp bx, ax
004afcde jle 0x4afcfc
004afce0 movzx eax, word ptr [esi + 0x13c]
004afce7 cmp ax, 0x1f4
004afceb jl 0x4afd31
004afced cmp ax, 0x257
004afcf1 jg 0x4afd31
004afcf3 cmp byte ptr [esi + 0x802], 0
004afcfa jne 0x4afd31
004afcfc cmp byte ptr [esi + 0x802], 0
004afd03 jne 0x4afd12
004afd05 add dword ptr [esi + 0x4c8], edi
004afd0b mov byte ptr [esi + 0x802], 1
004afd12 mov ecx, esi
004afd14 call 0x483ce0
004afd19 movsx ecx, bx
004afd1c push ecx
004afd1d push 0x21c
004afd22 mov ecx, esi
004afd24 call 0x487ba0
004afd29 pop ebp
004afd2a pop edi
004afd2b pop esi
004afd2c pop ebx
004afd2d add esp, 8
004afd30 ret 
004afd31 test dword ptr [esi + 0x7c8], 0x400
004afd3b je 0x4afda8
004afd3d cmp byte ptr [esi + 0x6af], 1
004afd44 jl 0x4afda8
004afd46 push 0x23d
004afd4b mov ecx, esi
004afd4d call 0x489610
004afd52 cmp bx, ax
004afd55 jle 0x4afd73
004afd57 movzx eax, word ptr [esi + 0x13c]
004afd5e cmp ax, 0x1f4
004afd62 jl 0x4afda8
004afd64 cmp ax, 0x257
004afd68 jg 0x4afda8