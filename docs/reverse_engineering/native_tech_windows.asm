00463810 cmp al, 1
00463812 add byte ptr [eax], al
00463814 add al, 0x74
00463816 imul ecx, dword ptr [ebx + 0x8428b16], 0x6a
0046381d add al, 0x8b
0046381f into 
00463820 call eax
00463822 mov ecx, esi
00463824 pop esi
00463825 jmp 0x469e80
0046382a cmp word ptr [esi + 0x13c], 5
00463832 je 0x463882
00463834 mov edx, dword ptr [esi]
00463836 mov eax, dword ptr [edx + 8]
00463839 push 5
0046383b mov ecx, esi
0046383d call eax
0046383f mov ecx, esi
00463841 pop esi
00463842 jmp 0x469e80
00463847 cmp ax, 1
0046384b je 0x463877
0046384d cmp ax, 2
00463851 je 0x463877
00463853 test ax, ax
00463856 je 0x463882
00463858 cmp ax, 3
0046385c je 0x463882
0046385e cmp ax, 0xa
00463862 je 0x463882
00463864 mov edx, dword ptr [esi]
00463866 mov eax, dword ptr [edx + 8]
00463869 push 0
0046386b mov ecx, esi
0046386d call eax
0046386f mov ecx, esi
00463871 pop esi
00463872 jmp 0x469e80
00463877 mov edx, dword ptr [esi]
00463879 mov eax, dword ptr [edx + 8]
0046387c push 3
0046387e mov ecx, esi
00463880 call eax
00463882 mov ecx, esi
00463884 pop esi
00463885 jmp 0x469e80
0046388a int3 
0046388b int3 
0046388c int3 
0046388d int3 
0046388e int3 
0046388f int3 
00463890 push esi
00463891 mov esi, ecx
00463893 mov eax, dword ptr [esi + 0x158]
00463899 test dword ptr [eax + 0x4c], 0x100000
004638a0 jne 0x4639ec
004638a6 cmp word ptr [esi + 0x4be], 0x64
004638ae jge 0x4639ec
004638b4 push ebx
004638b5 xor ebx, ebx
004638b7 cmp word ptr [esi + 0x184], bx
004638be jle 0x4639eb
004638c4 call 0x439850
004638c9 cmp byte ptr [esi + 0x4c4], bl
004638cf sete cl
004638d2 test cl, al
004638d4 jne 0x4639eb
004638da movzx eax, word ptr [esi + 0x4ba]
004638e1 cmp ax, bx
004638e4 je 0x4638f3
004638e6 add eax, -1
004638e9 pop ebx
004638ea mov word ptr [esi + 0x4ba], ax
004638f1 pop esi
004638f2 ret 
004638f3 cmp dword ptr [esi + 0x750], ebx
004638f9 jne 0x463991
004638ff cmp byte ptr [esi + 0x7cc], 3
00463906 jne 0x463991
0046390c mov edx, dword ptr [0x8971c8]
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
004851e0 or al, 0x6a
004851e2 add ecx, dword ptr [ebx + 0x5fd0ffce]
004851e8 pop esi
004851e9 pop ebx
004851ea add esp, 0x14
004851ed ret 
004851ee mov ecx, esi
004851f0 call 0x438c60
004851f5 test al, al
004851f7 je 0x485221
004851f9 mov edx, dword ptr [esi]
004851fb mov eax, dword ptr [edx + 8]
004851fe push 0x62
00485200 mov ecx, esi
00485202 call eax
00485204 cmp byte ptr [esi + 0x574], 0
0048520b jne 0x485216
0048520d cmp byte ptr [esi + 0x880], 0
00485214 je 0x485221
00485216 mov edx, dword ptr [esi]
00485218 mov eax, dword ptr [edx + 8]
0048521b push 0x63
0048521d mov ecx, esi
0048521f call eax
00485221 cmp dword ptr [esi + 0x144], 0
00485228 jne 0x484be3
0048522e cmp word ptr [esi + 0x142], 0
00485236 jne 0x484be3
0048523c cmp word ptr [esi + 0x140], 0
00485244 jne 0x484be3
0048524a cmp word ptr [esi + 0x13e], di
00485251 jne 0x484be3
00485257 movsx ecx, word ptr [esi + 0x7d0]
0048525e movsx edx, word ptr [esi + 0x7d2]
00485265 mov dword ptr [esp + 0xc], ecx
00485269 neg edx
0048526b pop edi
0048526c fild dword ptr [esp + 8]
00485270 mov dword ptr [esp + 8], edx
00485274 fld qword ptr [0x85aaf8]
0048527a fmul st(1), st(0)
0048527c fxch st(1)
0048527e fstp dword ptr [esi + 0xf4]
00485284 fimul dword ptr [esp + 8]
00485288 fstp dword ptr [esi + 0xf8]
0048528e fld dword ptr [0x8589f0]
00485294 fstp dword ptr [esi + 0x100]
0048529a pop esi
0048529b pop ebx
0048529c add esp, 0x14
0048529f ret 
004852a0 call 0x487ca0
004852a5 cmp dword ptr [esi + 0x52c], 0xf
004852ac mov edi, 1
004852b1 lea ebx, [edi + 1]
004852b4 je 0x485324
004852b6 movsx eax, byte ptr [esi + 0x104]
004852bd imul eax, dword ptr [esi + 0x754]
004852c4 test eax, eax
004852c6 jle 0x4852f5
004852c8 cmp dword ptr [esi + 0x75c], 0
004852cf ja 0x4852ec
004852d1 cmp dword ptr [esi + 0x760], 0
004852d8 ja 0x4852ec
004852da cmp dword ptr [esi + 0x764], 0
004852e1 ja 0x4852ec
004852e3 cmp dword ptr [esi + 0x768], 0
004852ea jbe 0x4852f3
004852ec mov word ptr [esi + 0x7d0], di
004852f3 test eax, eax
004852f5 jge 0x48535b
004852f7 cmp dword ptr [esi + 0x75c], 0
004852fe ja 0x48531b
00485300 cmp dword ptr [esi + 0x760], 0
00485307 ja 0x48531b
00485309 cmp dword ptr [esi + 0x764], 0
00485310 ja 0x48531b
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