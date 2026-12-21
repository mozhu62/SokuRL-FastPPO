RANGE 00489e90 0048a09e
00489e90 push ebx
00489e91 mov ebx, dword ptr [esp + 0xc]
00489e95 push esi
00489e96 mov esi, ecx
00489e98 test byte ptr [esi + 0x7c4], 4
00489e9f push edi
00489ea0 mov edi, dword ptr [esp + 0x10]
00489ea4 jne 0x489ed8
00489ea6 cmp dword ptr [esi + 0x768], 0
00489ead jbe 0x489ec1
00489eaf cmp dword ptr [esi + 0x758], 0
00489eb6 jge 0x489f36
00489eb8 cmp dword ptr [esi + 0x754], 0
00489ebf je 0x489ed8
00489ec1 cmp dword ptr [esi + 0x758], 0
00489ec8 jge 0x489f36
00489eca cmp dword ptr [esi + 0x754], 0
00489ed1 jne 0x489f36
00489ed3 cmp edi, 0x28
00489ed6 jl 0x489f36
00489ed8 push 0xd0
00489edd call 0x489610
00489ee2 movsx eax, ax
00489ee5 cmp edi, eax
00489ee7 jle 0x489eed
00489ee9 test ebx, ebx
00489eeb je 0x489f36
00489eed movzx ecx, word ptr [esi + 0x13c]
00489ef4 cmp cx, 0x12b
00489ef9 jle 0x489f0a
00489efb mov eax, dword ptr [esi + 0x190]
00489f01 test eax, eax
00489f03 je 0x489f0a
00489f05 cmp eax, 3
00489f08 jne 0x489f11
00489f0a cmp cx, 0x12c
00489f0f jge 0x489f36
00489f11 fldz 
00489f13 mov ecx, esi
00489f15 fstp dword ptr [esi + 0x12c]
00489f1b call 0x46d950
00489f20 mov edx, dword ptr [esi]
00489f22 mov eax, dword ptr [edx + 8]
00489f25 push 0xd0
00489f2a mov ecx, esi
00489f2c call eax
00489f2e pop edi
00489f2f pop esi
00489f30 mov al, 1
00489f32 pop ebx
00489f33 ret 8
00489f36 test byte ptr [esi + 0x7c4], 0x10
00489f3d jne 0x489f87
00489f3f cmp dword ptr [esi + 0x768], 0
00489f46 jbe 0x489f67
00489f48 cmp dword ptr [esi + 0x758], 0
00489f4f jge 0x489fe7
00489f55 movsx ecx, byte ptr [esi + 0x104]
00489f5c imul ecx, dword ptr [esi + 0x754]
00489f63 test ecx, ecx
00489f65 jg 0x489f87
00489f67 cmp dword ptr [esi + 0x758], 0
00489f6e jge 0x489fe7
00489f70 movsx edx, byte ptr [esi + 0x104]
00489f77 imul edx, dword ptr [esi + 0x754]
00489f7e test edx, edx
00489f80 jle 0x489fe7
00489f82 cmp edi, 0x28
00489f85 jl 0x489fe7
00489f87 push 0xd1
00489f8c mov ecx, esi
00489f8e call 0x489610
00489f93 movsx eax, ax
00489f96 cmp edi, eax
00489f98 jle 0x489f9e
00489f9a test ebx, ebx
00489f9c je 0x489fe7
00489f9e movzx ecx, word ptr [esi + 0x13c]
00489fa5 cmp cx, 0x12b
00489faa jle 0x489fbb
00489fac mov eax, dword ptr [esi + 0x190]
00489fb2 test eax, eax
00489fb4 je 0x489fbb
00489fb6 cmp eax, 3
00489fb9 jne 0x489fc2
00489fbb cmp cx, 0x12c
00489fc0 jge 0x489fe7
00489fc2 fldz 
00489fc4 mov ecx, esi
00489fc6 fstp dword ptr [esi + 0x12c]
00489fcc call 0x46d950
00489fd1 mov edx, dword ptr [esi]
00489fd3 mov eax, dword ptr [edx + 8]
00489fd6 push 0xd1
00489fdb mov ecx, esi
00489fdd call eax
00489fdf pop edi
00489fe0 pop esi
00489fe1 mov al, 1
00489fe3 pop ebx
00489fe4 ret 8
00489fe7 test byte ptr [esi + 0x7c4], 8
00489fee jne 0x48a038
00489ff0 cmp dword ptr [esi + 0x768], 0
00489ff7 jbe 0x48a018
00489ff9 cmp dword ptr [esi + 0x758], 0
0048a000 jge 0x48a098
0048a006 movsx ecx, byte ptr [esi + 0x104]
0048a00d imul ecx, dword ptr [esi + 0x754]
0048a014 test ecx, ecx
0048a016 jl 0x48a038
0048a018 cmp dword ptr [esi + 0x758], 0
0048a01f jge 0x48a098
0048a021 movsx edx, byte ptr [esi + 0x104]
0048a028 imul edx, dword ptr [esi + 0x754]
0048a02f test edx, edx
0048a031 jge 0x48a098
0048a033 cmp edi, 0x28
0048a036 jl 0x48a098
0048a038 push 0xd2
0048a03d mov ecx, esi
0048a03f call 0x489610
0048a044 movsx eax, ax
0048a047 cmp edi, eax
0048a049 jle 0x48a04f
0048a04b test ebx, ebx
0048a04d je 0x48a098
0048a04f movzx ecx, word ptr [esi + 0x13c]
0048a056 cmp cx, 0x12b
0048a05b jle 0x48a06c
0048a05d mov eax, dword ptr [esi + 0x190]
0048a063 test eax, eax
0048a065 je 0x48a06c
0048a067 cmp eax, 3
0048a06a jne 0x48a073
0048a06c cmp cx, 0x12c
0048a071 jge 0x48a098
0048a073 fldz 
0048a075 mov ecx, esi
0048a077 fstp dword ptr [esi + 0x12c]
0048a07d call 0x46d950
0048a082 mov edx, dword ptr [esi]
0048a084 mov eax, dword ptr [edx + 8]
0048a087 push 0xd2
0048a08c mov ecx, esi
0048a08e call eax
0048a090 pop edi
0048a091 pop esi
0048a092 mov al, 1
0048a094 pop ebx
0048a095 ret 8
0048a098 pop edi
0048a099 pop esi
0048a09a xor al, al
0048a09c pop ebx
RANGE 0048a380 0048a55a
0048a380 push esi
0048a381 mov esi, ecx
0048a383 movsx eax, byte ptr [esi + 0x49b]
0048a38a cmp eax, dword ptr [esp + 0x10]
0048a38e jge 0x48a464
0048a394 cmp word ptr [esi + 0x13c], 0xca
0048a39d jne 0x48a3b0
0048a39f movsx ecx, word ptr [esi + 0x13e]
0048a3a6 cmp ecx, dword ptr [esp + 0x14]
0048a3aa jl 0x48a464
0048a3b0 mov eax, dword ptr [esi + 0x7c4]
0048a3b6 test al, 1
0048a3b8 je 0x48a3c3
0048a3ba cmp byte ptr [esi + 0x104], 1
0048a3c1 je 0x48a3d8
0048a3c3 test al, 2
0048a3c5 je 0x48a464
0048a3cb cmp byte ptr [esi + 0x104], 0xff
0048a3d2 jne 0x48a464
0048a3d8 push 0xca
0048a3dd mov ecx, esi
0048a3df call 0x489610
0048a3e4 movsx edx, ax
0048a3e7 cmp dword ptr [esp + 8], edx
0048a3eb jle 0x48a3f4
0048a3ed cmp dword ptr [esp + 0xc], 0
0048a3f2 je 0x48a464
0048a3f4 fldz 
0048a3f6 fcom dword ptr [esi + 0xf8]
0048a3fc fnstsw ax
0048a3fe test ah, 1
0048a401 je 0x48a416
0048a403 fld dword ptr [esi + 0xf0]
0048a409 fcomp qword ptr [0x857b20]
0048a40f fnstsw ax
0048a411 test ah, 0x41
0048a414 jne 0x48a462
0048a416 movzx ecx, word ptr [esi + 0x13c]
0048a41d cmp cx, 0x12b
0048a422 jle 0x48a433
0048a424 mov eax, dword ptr [esi + 0x190]
0048a42a test eax, eax
0048a42c je 0x48a433
0048a42e cmp eax, 3
0048a431 jne 0x48a43a
0048a433 cmp cx, 0x12c
0048a438 jge 0x48a462
0048a43a mov ecx, esi
0048a43c fstp dword ptr [esi + 0x12c]
0048a442 call 0x46d950
0048a447 mov eax, dword ptr [esi]
0048a449 mov edx, dword ptr [eax + 8]
0048a44c add byte ptr [esi + 0x49b], 1
0048a453 push 0xca
0048a458 mov ecx, esi
0048a45a call edx
0048a45c mov al, 1
0048a45e pop esi
0048a45f ret 0x10
0048a462 fstp st(0)
0048a464 xor al, al
0048a466 pop esi
0048a467 ret 0x10
0048a46a int3 
0048a46b int3 
0048a46c int3 
0048a46d int3 
0048a46e int3 
0048a46f int3 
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
RANGE 0049260b 00492740
0049260b mov ecx, esi
0049260d call 0x438c60
00492612 mov edi, 1
00492617 cmp word ptr [esi + 0x13e], di
0049261e jne 0x492740
00492624 mov eax, dword ptr [esi + 0x144]
0049262a cdq 
0049262b mov ecx, 5
00492630 idiv ecx
00492632 test edx, edx
00492634 jne 0x4926be
0049263a fld dword ptr [esi + 0xec]
00492640 movzx edx, byte ptr [esi + 0x104]
00492647 fadd qword ptr [0x857990]
0049264d push edi
0049264e push edx
0049264f fstp qword ptr [esp + 0x20]
00492653 call 0x4098d0
00492658 xor edx, edx
0049265a mov ecx, 0xc8
0049265f div ecx
00492661 test edx, edx
00492663 mov dword ptr [esp + 0x28], edx
00492667 fild dword ptr [esp + 0x28]
0049266b jge 0x492673
0049266d fadd dword ptr [0x871554]
00492673 fadd dword ptr [esi + 0xf0]
00492679 push ecx
0049267a fstp dword ptr [esp + 0x20]
0049267e fld dword ptr [esp + 0x20]
00492682 fstp dword ptr [esp]
00492685 call 0x4098d0
0049268a xor edx, edx
0049268c mov ecx, 0x64
00492691 div ecx
00492693 test edx, edx
00492695 mov dword ptr [esp + 0x2c], edx
00492699 fild dword ptr [esp + 0x2c]
0049269d jge 0x4926a5
0049269f fadd dword ptr [0x871554]
004926a5 fsubr qword ptr [esp + 0x24]
004926a9 push ecx
004926aa mov ecx, esi
004926ac fstp dword ptr [esp + 0x24]
004926b0 fld dword ptr [esp + 0x24]
004926b4 fstp dword ptr [esp]
004926b7 push 0x7c
004926b9 call 0x438ce0
004926be cmp dword ptr [esi + 0x758], 0
004926c5 jge 0x4926fe
004926c7 movsx edx, byte ptr [esi + 0x104]
004926ce imul edx, dword ptr [esi + 0x754]
004926d5 mov eax, dword ptr [esi]
004926d7 test edx, edx
004926d9 mov edx, dword ptr [eax + 8]
004926dc mov ecx, esi
004926de jle 0x4926ef
004926e0 push 0xd4
004926e5 call edx
004926e7 pop edi
004926e8 pop esi
004926e9 pop ebp
004926ea pop ebx
004926eb mov esp, ebp
004926ed pop ebp
004926ee ret 
004926ef push 0xd3
004926f4 call edx
004926f6 pop edi
004926f7 pop esi
004926f8 pop ebp
004926f9 pop ebx
004926fa mov esp, ebp
004926fc pop ebp
004926fd ret 
004926fe add word ptr [esi + 0x7d0], di
00492705 movsx ecx, byte ptr [esi + 0x104]
0049270c imul ecx, dword ptr [esi + 0x754]
00492713 test ecx, ecx
00492715 movzx eax, word ptr [esi + 0x7d0]
0049271c jg 0x492724
0049271e cmp ax, 5
00492722 jg 0x49272a
00492724 cmp ax, 0x2d
00492728 jle 0x492740
0049272a mov edx, dword ptr [esi]
0049272c mov eax, dword ptr [edx + 8]
0049272f push 0xcc
00492734 mov ecx, esi
00492736 call eax
00492738 pop edi
00492739 pop esi
0049273a pop ebp
0049273b pop ebx
0049273c mov esp, ebp
0049273e pop ebp
0049273f ret 
