TECH 180 at 463985
00463921 jne 0x4639eb
00463927 push edi
00463928 mov ecx, esi
0046392a mov word ptr [esi + 0x4be], bx
00463931 call 0x469e80
00463936 mov edi, dword ptr [esi]
00463938 push 2
0046393a call 0x4099f0
0046393f add eax, 0xb4
00463944 add esp, 4
00463947 push eax
00463948 mov eax, dword ptr [edi + 8]
0046394b mov ecx, esi
0046394d call eax
0046394f pop edi
00463950 pop ebx
00463951 pop esi
00463952 ret 
00463953 mov ecx, esi
00463955 mov word ptr [esi + 0x4be], bx
0046395c call 0x469e80
00463961 mov edx, dword ptr [esi]
00463963 mov eax, dword ptr [edx + 8]
00463966 push 0xb5
0046396b mov ecx, esi
0046396d call eax
0046396f pop ebx
00463970 pop esi
00463971 ret 
00463972 mov ecx, esi
00463974 mov word ptr [esi + 0x4be], bx
0046397b call 0x469e80
00463980 mov edx, dword ptr [esi]
00463982 mov eax, dword ptr [edx + 8]
00463985 push 0xb4
0046398a mov ecx, esi
0046398c call eax
0046398e pop ebx
0046398f pop esi
00463990 ret 
00463991 cmp dword ptr [esi + 0x754], ebx
00463997 je 0x4639eb
00463999 mov ecx, dword ptr [esi + 0x768]
0046399f or ecx, dword ptr [esi + 0x764]
004639a5 or ecx, dword ptr [esi + 0x760]
004639ab or ecx, dword ptr [esi + 0x75c]
004639b1 je 0x4639eb
004639b3 mov ecx, esi
004639b5 mov word ptr [esi + 0x4be], bx
004639bc call 0x469e80
TECH 180 at 4639da
00463976 sahf 
00463977 mov esi, 0xe8000004
0046397c add byte ptr [ebp], ah
0046397f add byte ptr [ebx + 0x8428b16], cl
00463985 push 0xb4
0046398a mov ecx, esi
0046398c call eax
0046398e pop ebx
0046398f pop esi
00463990 ret 
00463991 cmp dword ptr [esi + 0x754], ebx
00463997 je 0x4639eb
00463999 mov ecx, dword ptr [esi + 0x768]
0046399f or ecx, dword ptr [esi + 0x764]
004639a5 or ecx, dword ptr [esi + 0x760]
004639ab or ecx, dword ptr [esi + 0x75c]
004639b1 je 0x4639eb
004639b3 mov ecx, esi
004639b5 mov word ptr [esi + 0x4be], bx
004639bc call 0x469e80
004639c1 movsx edx, byte ptr [esi + 0x104]
004639c8 imul edx, dword ptr [esi + 0x754]
004639cf mov eax, dword ptr [esi]
004639d1 test edx, edx
004639d3 mov edx, dword ptr [eax + 8]
004639d6 mov ecx, esi
004639d8 jle 0x4639e4
004639da push 0xb4
004639df call edx
004639e1 pop ebx
004639e2 pop esi
004639e3 ret 
004639e4 push 0xb5
004639e9 call edx
004639eb pop ebx
004639ec pop esi
004639ed ret 
004639ee int3 
004639ef int3 
004639f0 mov ax, word ptr [ecx + 0x186]
004639f7 mov word ptr [ecx + 0x184], ax
004639fe ret 
004639ff int3 
00463a00 push ebx
00463a01 movsx ebx, byte ptr [esp + 8]
00463a06 push esi
00463a07 mov esi, ecx
00463a09 push edi
00463a0a xor ecx, ecx
00463a0c xor edi, edi
00463a0e cmp ebx, ecx
00463a10 jle 0x463a8f
00463a12 push ebp
00463a13 jmp 0x463a22
TECH 180 at 487342
004872de ret 4
004872e1 push 0x15
004872e3 lea ecx, [esi + 0x130]
004872e9 call 0x438930
004872ee pop esi
004872ef xor al, al
004872f1 pop ebx
004872f2 ret 4
004872f5 mov byte ptr [esi + 0x880], 1
004872fc pop esi
004872fd xor al, al
004872ff pop ebx
00487300 ret 4
00487303 push 0x3c
00487305 push 0xff000000
0048730a call 0x43e2c0
0048730f add esp, 8
00487312 pop esi
00487313 xor al, al
00487315 pop ebx
00487316 ret 4
00487319 push 0x3c
0048731b push 0xff000000
00487320 call 0x43e280
00487325 add esp, 8
00487328 pop esi
00487329 xor al, al
0048732b pop ebx
0048732c ret 4
0048732f push 0x3c
00487331 push -1
00487333 call 0x43e2c0
00487338 add esp, 8
0048733b pop esi
0048733c xor al, al
0048733e pop ebx
0048733f ret 4
00487342 push 0xb4
00487347 push -1
00487349 call 0x43e280
0048734e add esp, 8
00487351 pop esi
00487352 xor al, al
00487354 pop ebx
00487355 ret 4
00487358 push 0xf
0048735a push 0xff000000
0048735f call 0x43e2c0
00487364 add esp, 8
00487367 pop esi
00487368 xor al, al
0048736a pop ebx
0048736b ret 4
0048736e push 0xf
00487370 push 0xff000000
00487375 call 0x43e280
0048737a add esp, 8
0048737d pop esi
TECH 180 at 4873aa
00487346 add byte ptr [edx - 1], ch
00487349 call 0x43e280
0048734e add esp, 8
00487351 pop esi
00487352 xor al, al
00487354 pop ebx
00487355 ret 4
00487358 push 0xf
0048735a push 0xff000000
0048735f call 0x43e2c0
00487364 add esp, 8
00487367 pop esi
00487368 xor al, al
0048736a pop ebx
0048736b ret 4
0048736e push 0xf
00487370 push 0xff000000
00487375 call 0x43e280
0048737a add esp, 8
0048737d pop esi
0048737e xor al, al
00487380 pop ebx
00487381 ret 4
00487384 push 0xf
00487386 push -1
00487388 call 0x43e2c0
0048738d add esp, 8
00487390 pop esi
00487391 xor al, al
00487393 pop ebx
00487394 ret 4
00487397 push 0xf
00487399 push -1
0048739b call 0x43e280
004873a0 add esp, 8
004873a3 pop esi
004873a4 xor al, al
004873a6 pop ebx
004873a7 ret 4
004873aa push 0xb4
004873af push -1
004873b1 call 0x43e2c0
004873b6 add esp, 8
004873b9 pop esi
004873ba xor al, al
004873bc pop ebx
004873bd ret 4
004873c0 mov byte ptr [esi + 0x80d], 1
004873c7 mov dword ptr [esi + 0x810], 0
004873d1 mov dword ptr [esi + 0x814], 0x78
004873db pop esi
004873dc xor al, al
004873de pop ebx
004873df ret 4
TECH 180 at 48d2e1
0048d27d xchg byte ptr [ebx + eax], bl
0048d281 add ch, bl
0048d283 fcomp st(1)
0048d285 inc eax
0048d286 or byte ptr [ebx + 0x2fa2e83e], cl
0048d28c cmp dword ptr [eax], eax
0048d28e mov edx, dword ptr [edi + 0xc]
0048d291 mov ecx, esi
0048d293 push eax
0048d294 call edx
0048d296 pop ebx
0048d297 pop edi
0048d298 pop esi
0048d299 add esp, 0x10
0048d29c ret 
0048d29d mov eax, dword ptr [esi + 0x35c]
0048d2a3 fstp st(0)
0048d2a5 fld dword ptr [eax + 8]
0048d2a8 mov ebx, dword ptr [esi]
0048d2aa call 0x820230
0048d2af mov edx, dword ptr [ebx + 0xc]
0048d2b2 mov ecx, esi
0048d2b4 push eax
0048d2b5 call edx
0048d2b7 mov ebx, 1
0048d2bc cmp word ptr [esi + 0x13e], bx
0048d2c3 jne 0x48d375
0048d2c9 fldz 
0048d2cb mov word ptr [esi + 0x36c], di
0048d2d2 fst dword ptr [esi + 0x11c]
0048d2d8 lea edi, [ebx + 0xb]
0048d2db fstp dword ptr [esi + 0x120]
0048d2e1 push 0xb4
0048d2e6 call 0x4099f0
0048d2eb test eax, eax
0048d2ed mov dword ptr [esp + 0x10], eax
0048d2f1 fild dword ptr [esp + 0x10]
0048d2f5 jge 0x48d2fd
0048d2f7 fadd dword ptr [0x871554]
0048d2fd fchs 
0048d2ff push 0x4b
0048d301 fstp dword ptr [esp + 0x18]
0048d305 call 0x4099f0
0048d30a add esp, 8
0048d30d test eax, eax
0048d30f mov dword ptr [esp + 0xc], eax
0048d313 fild dword ptr [esp + 0xc]
0048d317 jge 0x48d31f
TECH 181 at 463966
00463902 pop es
00463903 add byte ptr [eax], al
00463905 add ecx, dword ptr [edi]
00463907 test dword ptr [ebp - 0x75000000], eax
0046390d adc eax, 0x8971c8
00463912 mov eax, dword ptr [edx + 0x44]
00463915 sub eax, ebx
00463917 je 0x463972
00463919 sub eax, 1
0046391c je 0x463953
0046391e sub eax, 1
00463921 jne 0x4639eb
00463927 push edi
00463928 mov ecx, esi
0046392a mov word ptr [esi + 0x4be], bx
00463931 call 0x469e80
00463936 mov edi, dword ptr [esi]
00463938 push 2
0046393a call 0x4099f0
0046393f add eax, 0xb4
00463944 add esp, 4
00463947 push eax
00463948 mov eax, dword ptr [edi + 8]
0046394b mov ecx, esi
0046394d call eax
0046394f pop edi
00463950 pop ebx
00463951 pop esi
00463952 ret 
00463953 mov ecx, esi
00463955 mov word ptr [esi + 0x4be], bx
0046395c call 0x469e80
00463961 mov edx, dword ptr [esi]
00463963 mov eax, dword ptr [edx + 8]
00463966 push 0xb5
0046396b mov ecx, esi
0046396d call eax
0046396f pop ebx
00463970 pop esi
00463971 ret 
00463972 mov ecx, esi
00463974 mov word ptr [esi + 0x4be], bx
0046397b call 0x469e80
00463980 mov edx, dword ptr [esi]
00463982 mov eax, dword ptr [edx + 8]
00463985 push 0xb4
0046398a mov ecx, esi
0046398c call eax
0046398e pop ebx
0046398f pop esi
00463990 ret 
00463991 cmp dword ptr [esi + 0x754], ebx
00463997 je 0x4639eb
00463999 mov ecx, dword ptr [esi + 0x768]
TECH 181 at 4639e4
00463980 mov edx, dword ptr [esi]
00463982 mov eax, dword ptr [edx + 8]
00463985 push 0xb4
0046398a mov ecx, esi
0046398c call eax
0046398e pop ebx
0046398f pop esi
00463990 ret 
00463991 cmp dword ptr [esi + 0x754], ebx
00463997 je 0x4639eb
00463999 mov ecx, dword ptr [esi + 0x768]
0046399f or ecx, dword ptr [esi + 0x764]
004639a5 or ecx, dword ptr [esi + 0x760]
004639ab or ecx, dword ptr [esi + 0x75c]
004639b1 je 0x4639eb
004639b3 mov ecx, esi
004639b5 mov word ptr [esi + 0x4be], bx
004639bc call 0x469e80
004639c1 movsx edx, byte ptr [esi + 0x104]
004639c8 imul edx, dword ptr [esi + 0x754]
004639cf mov eax, dword ptr [esi]
004639d1 test edx, edx
004639d3 mov edx, dword ptr [eax + 8]
004639d6 mov ecx, esi
004639d8 jle 0x4639e4
004639da push 0xb4
004639df call edx
004639e1 pop ebx
004639e2 pop esi
004639e3 ret 
004639e4 push 0xb5
004639e9 call edx
004639eb pop ebx
004639ec pop esi
004639ed ret 
004639ee int3 
004639ef int3 
004639f0 mov ax, word ptr [ecx + 0x186]
004639f7 mov word ptr [ecx + 0x184], ax
004639fe ret 
004639ff int3 
00463a00 push ebx
00463a01 movsx ebx, byte ptr [esp + 8]
00463a06 push esi
00463a07 mov esi, ecx
00463a09 push edi
00463a0a xor ecx, ecx
00463a0c xor edi, edi
00463a0e cmp ebx, ecx
00463a10 jle 0x463a8f
00463a12 push ebp
00463a13 jmp 0x463a22
00463a15 jmp 0x463a20
00463a17 lea esp, [esp]
00463a1e mov edi, edi
TECH 197 at 485386
00485322 jmp 0x48535b
00485324 cmp word ptr [0x8971cc], 0xa
0048532c jle 0x485336
0048532e add word ptr [0x8971cc], -0xa
00485336 movzx eax, word ptr [esi + 0x184]
0048533d test ax, ax
00485340 jle 0x48535b
00485342 cmp ax, 0x32
00485346 jle 0x485354
00485348 add eax, -0x32
0048534b mov word ptr [esi + 0x184], ax
00485352 jmp 0x48535b
00485354 mov word ptr [esi + 0x184], di
0048535b mov ecx, esi
0048535d call 0x438c60
00485362 test al, al
00485364 je 0x484be3
0048536a mov eax, dword ptr [esi]
0048536c mov edx, dword ptr [eax + 8]
0048536f push 0xc7
00485374 mov ecx, esi
00485376 call edx
00485378 cmp word ptr [esi + 0x7d0], di
0048537f jne 0x48538f
00485381 mov eax, dword ptr [esi]
00485383 mov edx, dword ptr [eax + 8]
00485386 push 0xc5
0048538b mov ecx, esi
0048538d call edx
0048538f cmp word ptr [esi + 0x7d0], bx
00485396 jne 0x484be3
0048539c mov eax, dword ptr [esi]
0048539e mov edx, dword ptr [eax + 8]
004853a1 push 0xc6
004853a6 mov ecx, esi
004853a8 call edx
004853aa pop edi
004853ab pop esi
004853ac pop ebx
004853ad add esp, 0x14
004853b0 ret 
004853b1 call 0x487ca0
004853b6 cmp word ptr [esi + 0x13e], 3
004853be jne 0x4853e2
TECH 198 at 4853a1
0048533d test ax, ax
00485340 jle 0x48535b
00485342 cmp ax, 0x32
00485346 jle 0x485354
00485348 add eax, -0x32
0048534b mov word ptr [esi + 0x184], ax
00485352 jmp 0x48535b
00485354 mov word ptr [esi + 0x184], di
0048535b mov ecx, esi
0048535d call 0x438c60
00485362 test al, al
00485364 je 0x484be3
0048536a mov eax, dword ptr [esi]
0048536c mov edx, dword ptr [eax + 8]
0048536f push 0xc7
00485374 mov ecx, esi
00485376 call edx
00485378 cmp word ptr [esi + 0x7d0], di
0048537f jne 0x48538f
00485381 mov eax, dword ptr [esi]
00485383 mov edx, dword ptr [eax + 8]
00485386 push 0xc5
0048538b mov ecx, esi
0048538d call edx
0048538f cmp word ptr [esi + 0x7d0], bx
00485396 jne 0x484be3
0048539c mov eax, dword ptr [esi]
0048539e mov edx, dword ptr [eax + 8]
004853a1 push 0xc6
004853a6 mov ecx, esi
004853a8 call edx
004853aa pop edi
004853ab pop esi
004853ac pop ebx
004853ad add esp, 0x14
004853b0 ret 
004853b1 call 0x487ca0
004853b6 cmp word ptr [esi + 0x13e], 3
004853be jne 0x4853e2
004853c0 mov al, byte ptr [esi + 0x113]
004853c6 cmp al, 3
004853c8 mov byte ptr [esi + 0x135], 0
004853cf jbe 0x4853db
004853d1 sub al, 3
004853d3 mov byte ptr [esi + 0x113], al
004853d9 jmp 0x4853e2
TECH 199 at 48536f
0048530b pop es
0048530d add byte ptr [eax], al
0048530f add byte ptr [edi + 9], dh
00485312 cmp dword ptr [esi + 0x768], 0
00485319 jbe 0x48535b
0048531b mov word ptr [esi + 0x7d0], bx
00485322 jmp 0x48535b
00485324 cmp word ptr [0x8971cc], 0xa
0048532c jle 0x485336
0048532e add word ptr [0x8971cc], -0xa
00485336 movzx eax, word ptr [esi + 0x184]
0048533d test ax, ax
00485340 jle 0x48535b
00485342 cmp ax, 0x32
00485346 jle 0x485354
00485348 add eax, -0x32
0048534b mov word ptr [esi + 0x184], ax
00485352 jmp 0x48535b
00485354 mov word ptr [esi + 0x184], di
0048535b mov ecx, esi
0048535d call 0x438c60
00485362 test al, al
00485364 je 0x484be3
0048536a mov eax, dword ptr [esi]
0048536c mov edx, dword ptr [eax + 8]
0048536f push 0xc7
00485374 mov ecx, esi
00485376 call edx
00485378 cmp word ptr [esi + 0x7d0], di
0048537f jne 0x48538f
00485381 mov eax, dword ptr [esi]
00485383 mov edx, dword ptr [eax + 8]
00485386 push 0xc5
0048538b mov ecx, esi
0048538d call edx
0048538f cmp word ptr [esi + 0x7d0], bx
00485396 jne 0x484be3
0048539c mov eax, dword ptr [esi]
0048539e mov edx, dword ptr [eax + 8]
004853a1 push 0xc6
004853a6 mov ecx, esi
004853a8 call edx
004853aa pop edi
TECH 199 at 48546e
0048540a add byte ptr [eax], al
0048540c jne 0x484be3
00485412 mov ebx, 2
00485417 cmp word ptr [esi + 0x13e], bx
0048541e jne 0x484be3
00485424 cmp byte ptr [esi + 0x576], 0
0048542b jne 0x485485
0048542d cmp byte ptr [esi + 0x880], 0
00485434 jne 0x485485
00485436 cmp byte ptr [esi + 0x5e6], 0
0048543d jle 0x485469
0048543f cmp byte ptr [esi + 0x7cc], bl
00485445 jne 0x485469
00485447 push 0
00485449 lea ecx, [esi + 0x5e8]
0048544f call 0x456c80
00485454 cmp word ptr [eax], 0xf8
00485459 jl 0x485469
0048545b mov ecx, esi
0048545d call 0x4639f0
00485462 mov byte ptr [esi + 0x868], 0
00485469 mov eax, dword ptr [esi]
0048546b mov edx, dword ptr [eax + 8]
0048546e push 0xc7
00485473 mov ecx, esi
00485475 call edx
00485477 mov byte ptr [esi + 0x574], 0
0048547e mov byte ptr [esi + 0x577], 1
00485485 pop edi
00485486 mov byte ptr [esi + 0x880], 0
0048548d pop esi
0048548e pop ebx
0048548f add esp, 0x14
00485492 ret 
00485493 fld dword ptr [esi + 0x12c]
00485499 pop edi
0048549a fsub qword ptr [0x867830]
004854a0 fstp dword ptr [esi + 0x12c]
004854a6 pop esi
004854a7 pop ebx