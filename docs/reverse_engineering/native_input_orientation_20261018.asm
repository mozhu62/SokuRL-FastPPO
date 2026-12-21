; 原生 1.10a 朝向与输入分发证据。
; EXE SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e


FUNCTION 0x463890
00463890 push       esi
00463891 mov        esi, ecx
00463893 mov        eax, dword ptr [esi + 0x158]
00463899 test       dword ptr [eax + 0x4c], 0x100000
004638A0 jne        0x4639ec
004638A6 cmp        word ptr [esi + 0x4be], 0x64
004638AE jge        0x4639ec
004638B4 push       ebx
004638B5 xor        ebx, ebx
004638B7 cmp        word ptr [esi + 0x184], bx
004638BE jle        0x4639eb
004638C4 call       0x439850
004638C9 cmp        byte ptr [esi + 0x4c4], bl
004638CF sete       cl
004638D2 test       cl, al
004638D4 jne        0x4639eb
004638DA movzx      eax, word ptr [esi + 0x4ba]
004638E1 cmp        ax, bx
004638E4 je         0x4638f3
004638E6 add        eax, -1
004638E9 pop        ebx
004638EA mov        word ptr [esi + 0x4ba], ax
004638F1 pop        esi
004638F2 ret        
004638F3 cmp        dword ptr [esi + 0x750], ebx
004638F9 jne        0x463991
004638FF cmp        byte ptr [esi + 0x7cc], 3
00463906 jne        0x463991
0046390C mov        edx, dword ptr [0x8971c8]
00463912 mov        eax, dword ptr [edx + 0x44]
00463915 sub        eax, ebx
00463917 je         0x463972
00463919 sub        eax, 1
0046391C je         0x463953
0046391E sub        eax, 1
00463921 jne        0x4639eb
00463927 push       edi
00463928 mov        ecx, esi
0046392A mov        word ptr [esi + 0x4be], bx
00463931 call       0x469e80
00463936 mov        edi, dword ptr [esi]
00463938 push       2
0046393A call       0x4099f0
0046393F add        eax, 0xb4
00463944 add        esp, 4
00463947 push       eax
00463948 mov        eax, dword ptr [edi + 8]
0046394B mov        ecx, esi
0046394D call       eax
0046394F pop        edi
00463950 pop        ebx
00463951 pop        esi
00463952 ret        
00463953 mov        ecx, esi
00463955 mov        word ptr [esi + 0x4be], bx
0046395C call       0x469e80
00463961 mov        edx, dword ptr [esi]
00463963 mov        eax, dword ptr [edx + 8]
00463966 push       0xb5
0046396B mov        ecx, esi
0046396D call       eax
0046396F pop        ebx
00463970 pop        esi
00463971 ret        
00463972 mov        ecx, esi
00463974 mov        word ptr [esi + 0x4be], bx
0046397B call       0x469e80
00463980 mov        edx, dword ptr [esi]
00463982 mov        eax, dword ptr [edx + 8]
00463985 push       0xb4
0046398A mov        ecx, esi
0046398C call       eax
0046398E pop        ebx
0046398F pop        esi
00463990 ret        
00463991 cmp        dword ptr [esi + 0x754], ebx
00463997 je         0x4639eb
00463999 mov        ecx, dword ptr [esi + 0x768]
0046399F or         ecx, dword ptr [esi + 0x764]
004639A5 or         ecx, dword ptr [esi + 0x760]
004639AB or         ecx, dword ptr [esi + 0x75c]
004639B1 je         0x4639eb
004639B3 mov        ecx, esi
004639B5 mov        word ptr [esi + 0x4be], bx
004639BC call       0x469e80
004639C1 movsx      edx, byte ptr [esi + 0x104]
004639C8 imul       edx, dword ptr [esi + 0x754]
004639CF mov        eax, dword ptr [esi]
004639D1 test       edx, edx
004639D3 mov        edx, dword ptr [eax + 8]
004639D6 mov        ecx, esi
004639D8 jle        0x4639e4
004639DA push       0xb4
004639DF call       edx
004639E1 pop        ebx
004639E2 pop        esi
004639E3 ret        
004639E4 push       0xb5
004639E9 call       edx
004639EB pop        ebx
004639EC pop        esi
004639ED ret        
004639EE int3       
004639EF int3       

FUNCTION 0x463ce0
00463CE0 push       esi
00463CE1 mov        esi, ecx
00463CE3 cmp        word ptr [esi + 0x196], 0
00463CEB jne        0x463d74
00463CF1 mov        eax, dword ptr [esi + 0x170]
00463CF7 cmp        word ptr [eax + 0x4a8], 0
00463CFF jne        0x463d74
00463D01 call       0x469ee0
00463D06 test       al, al
00463D08 je         0x463d26
00463D0A mov        edx, dword ptr [esi]
00463D0C mov        eax, dword ptr [edx + 0x48]
00463D0F mov        ecx, esi
00463D11 call       eax
00463D13 cmp        word ptr [esi + 0x4c0], 0
00463D1B jne        0x463d26
00463D1D mov        word ptr [esi + 0x4be], 0
00463D26 movzx      eax, word ptr [esi + 0x13c]
00463D2D cmp        ax, 0x32
00463D31 jl         0x463d4f
00463D33 cmp        ax, 0x96
00463D37 jge        0x463d4f
00463D39 fldz       
00463D3B fcomp      dword ptr [esi + 0xf0]
00463D41 fnstsw     ax
00463D43 test       ah, 5
00463D46 jp         0x463d4f
00463D48 mov        ecx, esi
00463D4A call       0x463890
00463D4F cmp        word ptr [esi + 0x13c], 0x12c
00463D58 jge        0x463d6a
00463D5A cmp        byte ptr [esi + 0x7ac], 6
00463D61 jg         0x463d6a
00463D63 mov        ecx, esi
00463D65 call       0x46cac0
00463D6A mov        edx, dword ptr [esi]
00463D6C mov        eax, dword ptr [edx + 0x50]
00463D6F mov        ecx, esi
00463D71 pop        esi
00463D72 jmp        eax
00463D74 pop        esi
00463D75 ret        
00463D76 int3       
00463D77 int3       
00463D78 int3       
00463D79 int3       
00463D7A int3       
00463D7B int3       
00463D7C int3       
00463D7D int3       
00463D7E int3       
00463D7F int3       
00463D80 mov        eax, dword ptr [ecx + 0x158]
00463D86 mov        eax, dword ptr [eax + 0x4c]
00463D89 and        eax, dword ptr [esp + 4]
00463D8D ret        4
00463D90 sub        esp, 8
00463D93 mov        edx, dword ptr [ecx + 0x168]
00463D99 fld        dword ptr [edx + 0x530]
00463D9F mov        al, byte ptr [ecx + 0x18c]
00463DA5 test       al, al
00463DA7 push       ebx
00463DA8 push       esi
00463DA9 mov        esi, dword ptr [ecx + 0x16c]
00463DAF push       edi
00463DB0 mov        edi, dword ptr [ecx + 0x170]
00463DB6 fmul       dword ptr [edi + 0x534]
00463DBC fstp       dword ptr [esp + 0xc]
00463DC0 fld        dword ptr [esp + 0xc]
00463DC4 fmul       dword ptr [esi + 0x4b0]
00463DCA fstp       dword ptr [esp + 0xc]
00463DCE jl         0x463dfb
00463DD0 cmp        al, 0x20
00463DD2 jge        0x463dfb
00463DD4 movsx      eax, al
00463DD7 movsx      eax, byte ptr [eax + edx + 0x6a4]
00463DDF mov        dword ptr [esp + 0x10], eax
00463DE3 fild       dword ptr [esp + 0x10]
00463DE7 fdiv       qword ptr [0x871520]
00463DED fadd       qword ptr [0x8677c8]
00463DF3 fmul       dword ptr [esp + 0xc]
00463DF7 fstp       dword ptr [esp + 0xc]
00463DFB mov        eax, dword ptr [ecx + 0x158]
00463E01 mov        eax, dword ptr [eax + 0x50]
00463E04 mov        ebx, eax
00463E06 and        ebx, 0x1000
00463E0C je         0x463e1c
00463E0E fld        dword ptr [edx + 0x544]
00463E14 fmul       dword ptr [esp + 0xc]
00463E18 fstp       dword ptr [esp + 0xc]
00463E1C test       eax, 0x800
00463E21 je         0x463e31
00463E23 fld        dword ptr [edx + 0x548]
00463E29 fmul       dword ptr [esp + 0xc]
00463E2D fstp       dword ptr [esp + 0xc]
00463E31 mov        al, byte ptr [esi + 0x4ad]
00463E37 fld        qword ptr [0x8579d8]
00463E3D test       al, 1
00463E3F je         0x463e4b
00463E41 fld        dword ptr [esp + 0xc]
00463E45 fmul       st(1)
00463E47 fstp       dword ptr [esp + 0xc]
00463E4B test       al, 2
00463E4D je         0x463e59
00463E4F fld        dword ptr [esp + 0xc]
00463E53 fmul       st(1)
00463E55 fstp       dword ptr [esp + 0xc]
00463E59 test       al, 4
00463E5B je         0x463e67
00463E5D fmul       dword ptr [esp + 0xc]
00463E61 fstp       dword ptr [esp + 0xc]
00463E65 jmp        0x463e69
00463E67 fstp       st(0)
00463E69 test       al, 8
00463E6B je         0x463e7b
00463E6D fld        dword ptr [esp + 0xc]
00463E71 fmul       qword ptr [0x85a298]
00463E77 fstp       dword ptr [esp + 0xc]
00463E7B test       al, 0x10
00463E7D je         0x463e8d
00463E7F fld        dword ptr [esp + 0xc]
00463E83 fmul       qword ptr [0x85a290]
00463E89 fstp       dword ptr [esp + 0xc]
00463E8D test       ebx, ebx

FUNCTION 0x48a220
0048A220 push       esi
0048A221 mov        esi, ecx
0048A223 mov        eax, dword ptr [esi + 0x7c4]
0048A229 test       al, 1
0048A22B push       edi
0048A22C mov        edi, dword ptr [esp + 0xc]
0048A230 je         0x48a23b
0048A232 cmp        byte ptr [esi + 0x104], 1
0048A239 je         0x48a26c
0048A23B test       al, 2
0048A23D je         0x48a248
0048A23F cmp        byte ptr [esi + 0x104], 0xff
0048A246 je         0x48a26c
0048A248 cmp        dword ptr [esi + 0x768], 0
0048A24F jbe        0x48a2d0
0048A251 cmp        dword ptr [esi + 0x758], 0
0048A258 jne        0x48a2d0
0048A25A movsx      eax, byte ptr [esi + 0x104]
0048A261 imul       eax, dword ptr [esi + 0x754]
0048A268 test       eax, eax
0048A26A jle        0x48a2d0
0048A26C cmp        word ptr [esi + 0x13c], 0xcc
0048A275 je         0x48a2d0
0048A277 push       0xc8
0048A27C call       0x489610
0048A281 movsx      ecx, ax
0048A284 cmp        edi, ecx
0048A286 jg         0x48a2d0
0048A288 movzx      ecx, word ptr [esi + 0x13c]
0048A28F cmp        cx, 0x12b
0048A294 jle        0x48a2a5
0048A296 mov        eax, dword ptr [esi + 0x190]
0048A29C test       eax, eax
0048A29E je         0x48a2a5
0048A2A0 cmp        eax, 3
0048A2A3 jne        0x48a2ac
0048A2A5 cmp        cx, 0x12c
0048A2AA jge        0x48a2d0
0048A2AC fldz       
0048A2AE mov        ecx, esi
0048A2B0 fstp       dword ptr [esi + 0x12c]
0048A2B6 call       0x46d950
0048A2BB mov        edx, dword ptr [esi]
0048A2BD mov        eax, dword ptr [edx + 8]
0048A2C0 push       0xc8
0048A2C5 mov        ecx, esi
0048A2C7 call       eax
0048A2C9 pop        edi
0048A2CA mov        al, 1
0048A2CC pop        esi
0048A2CD ret        8
0048A2D0 mov        eax, dword ptr [esi + 0x7c4]
0048A2D6 test       al, 2
0048A2D8 je         0x48a2e3
0048A2DA cmp        byte ptr [esi + 0x104], 1
0048A2E1 je         0x48a314
0048A2E3 test       al, 1
0048A2E5 je         0x48a2f0
0048A2E7 cmp        byte ptr [esi + 0x104], 0xff
0048A2EE je         0x48a314
0048A2F0 cmp        dword ptr [esi + 0x768], 0
0048A2F7 jbe        0x48a376
0048A2F9 cmp        dword ptr [esi + 0x758], 0
0048A300 jne        0x48a376
0048A302 movsx      ecx, byte ptr [esi + 0x104]
0048A309 imul       ecx, dword ptr [esi + 0x754]
0048A310 test       ecx, ecx
0048A312 jge        0x48a376
0048A314 push       0xc9
0048A319 mov        ecx, esi
0048A31B call       0x489610
0048A320 movsx      edx, ax
0048A323 cmp        edi, edx
0048A325 jle        0x48a32e
0048A327 cmp        dword ptr [esp + 0x10], 0
0048A32C je         0x48a376
0048A32E movzx      ecx, word ptr [esi + 0x13c]
0048A335 cmp        cx, 0x12b
0048A33A jle        0x48a34b
0048A33C mov        eax, dword ptr [esi + 0x190]
0048A342 test       eax, eax
0048A344 je         0x48a34b
0048A346 cmp        eax, 3
0048A349 jne        0x48a352
0048A34B cmp        cx, 0x12c
0048A350 jge        0x48a376
0048A352 fldz       
0048A354 mov        ecx, esi
0048A356 fstp       dword ptr [esi + 0x12c]
0048A35C call       0x46d950
0048A361 mov        eax, dword ptr [esi]
0048A363 mov        edx, dword ptr [eax + 8]
0048A366 push       0xc9
0048A36B mov        ecx, esi
0048A36D call       edx
0048A36F pop        edi
0048A370 mov        al, 1
0048A372 pop        esi
0048A373 ret        8
0048A376 pop        edi
0048A377 xor        al, al
0048A379 pop        esi
0048A37A ret        8
0048A37D int3       
0048A37E int3       
0048A37F int3       

FUNCTION 0x469e80
00469E80 fld        dword ptr [ecx + 0xec]
00469E86 mov        dl, byte ptr [ecx + 0x104]
00469E8C push       esi
00469E8D mov        esi, dword ptr [ecx + 0x170]
00469E93 fld        dword ptr [esi + 0xec]
00469E99 fcompp     
00469E9B fnstsw     ax
00469E9D test       ah, 0x41
00469EA0 jne        0x469eb3
00469EA2 xor        eax, eax
00469EA4 cmp        dl, 1
00469EA7 mov        byte ptr [ecx + 0x104], 1
00469EAE setne      al
00469EB1 pop        esi
00469EB2 ret        
00469EB3 fld        dword ptr [ecx + 0xec]
00469EB9 fld        dword ptr [esi + 0xec]
00469EBF fcompp     
00469EC1 fnstsw     ax
00469EC3 test       ah, 5
00469EC6 jp         0x469ed9
00469EC8 xor        eax, eax
00469ECA cmp        dl, 0xff
00469ECD mov        byte ptr [ecx + 0x104], 0xff
00469ED4 setne      al
00469ED7 pop        esi
00469ED8 ret        
00469ED9 xor        al, al
00469EDB pop        esi
00469EDC ret        
00469EDD int3       
00469EDE int3       
00469EDF int3       


FUNCTION 0x4636d0
004636D0 push       esi
004636D1 mov        esi, ecx
004636D3 call       0x439850
004636D8 cmp        byte ptr [esi + 0x4c4], 0
004636DF sete       cl
004636E2 test       cl, al
004636E4 je         0x4636f4
004636E6 mov        byte ptr [esi + 0x49b], 0
004636ED mov        byte ptr [esi + 0x49c], 0
004636F4 mov        edx, dword ptr [esi + 0x15c]
004636FA cmp        word ptr [edx + 0x10], 0
004636FF jne        0x46375f
00463701 mov        ecx, esi
00463703 call       0x439850
00463708 cmp        byte ptr [esi + 0x4c4], 0
0046370F sete       cl
00463712 test       cl, al
00463714 je         0x46375f
00463716 movzx      eax, word ptr [esi + 0x13c]
0046371D cmp        ax, 6
00463721 je         0x46375f
00463723 cmp        ax, 7
00463727 je         0x46375f
00463729 cmp        ax, 8
0046372D je         0x46375f
0046372F mov        ecx, dword ptr [esi + 0x758]
00463735 test       ecx, ecx
00463737 jge        0x46379f
00463739 mov        ecx, esi
0046373B call       0x469e80
00463740 mov        ecx, dword ptr [esi + 0x754]
00463746 test       ecx, ecx
00463748 jne        0x463761
0046374A cmp        word ptr [esi + 0x13c], 6
00463752 je         0x46375f
00463754 mov        edx, dword ptr [esi]
00463756 mov        eax, dword ptr [edx + 8]
00463759 push       6
0046375B mov        ecx, esi
0046375D call       eax
0046375F pop        esi
00463760 ret        
00463761 movsx      eax, byte ptr [esi + 0x104]
00463768 imul       eax, ecx
0046376B test       eax, eax
0046376D jle        0x463786
0046376F cmp        word ptr [esi + 0x13c], 7
00463777 je         0x46375f
00463779 mov        edx, dword ptr [esi]
0046377B mov        eax, dword ptr [edx + 8]
0046377E push       7
00463780 mov        ecx, esi
00463782 call       eax
00463784 pop        esi
00463785 ret        
00463786 jge        0x46375f
00463788 cmp        word ptr [esi + 0x13c], 8
00463790 je         0x46375f
00463792 mov        edx, dword ptr [esi]
00463794 mov        eax, dword ptr [edx + 8]
00463797 push       8
00463799 mov        ecx, esi
0046379B call       eax
0046379D pop        esi
0046379E ret        
0046379F jle        0x4637eb
004637A1 cmp        ax, 2
004637A5 je         0x4637c4
004637A7 cmp        ax, 1
004637AB je         0x463882
004637B1 mov        edx, dword ptr [esi]
004637B3 mov        eax, dword ptr [edx + 8]
004637B6 push       1
004637B8 mov        ecx, esi
004637BA call       eax
004637BC mov        ecx, esi
004637BE pop        esi
004637BF jmp        0x469e80
004637C4 cmp        ax, 1
004637C8 je         0x463882
004637CE cmp        ax, 2
004637D2 je         0x463882
004637D8 mov        edx, dword ptr [esi]
004637DA mov        eax, dword ptr [edx + 8]
004637DD push       2
004637DF mov        ecx, esi
004637E1 call       eax
004637E3 mov        ecx, esi
004637E5 pop        esi
004637E6 jmp        0x469e80
004637EB cmp        dword ptr [esi + 0x754], 0
004637F2 je         0x463847
004637F4 mov        ecx, esi
004637F6 call       0x469e80
004637FB movsx      ecx, byte ptr [esi + 0x104]
00463802 imul       ecx, dword ptr [esi + 0x754]
00463809 test       ecx, ecx
0046380B jle        0x46382a
0046380D cmp        word ptr [esi + 0x13c], 4
00463815 je         0x463882
00463817 mov        edx, dword ptr [esi]
00463819 mov        eax, dword ptr [edx + 8]
0046381C push       4
0046381E mov        ecx, esi
00463820 call       eax
00463822 mov        ecx, esi
00463824 pop        esi
00463825 jmp        0x469e80
0046382A cmp        word ptr [esi + 0x13c], 5
00463832 je         0x463882
00463834 mov        edx, dword ptr [esi]
00463836 mov        eax, dword ptr [edx + 8]
00463839 push       5
0046383B mov        ecx, esi
0046383D call       eax
0046383F mov        ecx, esi
00463841 pop        esi
00463842 jmp        0x469e80
00463847 cmp        ax, 1
0046384B je         0x463877
0046384D cmp        ax, 2
00463851 je         0x463877
00463853 test       ax, ax
00463856 je         0x463882
00463858 cmp        ax, 3
0046385C je         0x463882
0046385E cmp        ax, 0xa
00463862 je         0x463882
00463864 mov        edx, dword ptr [esi]
00463866 mov        eax, dword ptr [edx + 8]
00463869 push       0
0046386B mov        ecx, esi
0046386D call       eax
0046386F mov        ecx, esi
00463871 pop        esi
00463872 jmp        0x469e80
00463877 mov        edx, dword ptr [esi]
00463879 mov        eax, dword ptr [edx + 8]
0046387C push       3
0046387E mov        ecx, esi
00463880 call       eax
00463882 mov        ecx, esi
00463884 pop        esi
00463885 jmp        0x469e80
0046388A int3       
0046388B int3       
0046388C int3       
0046388D int3       
0046388E int3       
0046388F int3       