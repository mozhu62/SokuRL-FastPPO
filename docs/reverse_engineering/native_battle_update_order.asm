; 实际循环先更新 Player 动画，再分发输入；DLL 在完整场景 process 后读取。
RANGE 0046df40 0046dfb8
0046df40 jmp 0x46df02
0046df42 xor edi, edi
0046df44 mov ecx, dword ptr [esi + 0x40]
0046df47 test ecx, ecx
0046df49 je 0x46df7e
0046df4b mov eax, dword ptr [esi + 0x44]
0046df4e sub eax, ecx
0046df50 sar eax, 2
0046df53 cmp edi, eax
0046df55 jae 0x46df7e
0046df57 test ecx, ecx
0046df59 je 0x46df67
0046df5b mov eax, dword ptr [esi + 0x44]
0046df5e sub eax, ecx
0046df60 sar eax, 2
0046df63 cmp edi, eax
0046df65 jb 0x46df6c
0046df67 call 0x81ff70
0046df6c mov eax, dword ptr [esi + 0x40]
0046df6f mov ecx, dword ptr [eax + edi*4]
0046df72 mov edx, dword ptr [ecx]
0046df74 mov eax, dword ptr [edx + 0x28]
0046df77 call eax
0046df79 add edi, 1
0046df7c jmp 0x46df44
0046df7e xor edi, edi
0046df80 mov ecx, dword ptr [esi + 0x40]
0046df83 test ecx, ecx
0046df85 je 0x46dfb8
0046df87 mov eax, dword ptr [esi + 0x44]
0046df8a sub eax, ecx
0046df8c sar eax, 2
0046df8f cmp edi, eax
0046df91 jae 0x46dfb8
0046df93 test ecx, ecx
0046df95 je 0x46dfa3
0046df97 mov eax, dword ptr [esi + 0x44]
0046df9a sub eax, ecx
0046df9c sar eax, 2
0046df9f cmp edi, eax
0046dfa1 jb 0x46dfa8
0046dfa3 call 0x81ff70
0046dfa8 mov ecx, dword ptr [esi + 0x40]
0046dfab mov ecx, dword ptr [ecx + edi*4]
0046dfae call 0x463ce0
0046dfb3 add edi, 1
0046dfb6 jmp 0x46df80
RANGE 00463ce0 00463d76
00463ce0 push esi
00463ce1 mov esi, ecx
00463ce3 cmp word ptr [esi + 0x196], 0
00463ceb jne 0x463d74
00463cf1 mov eax, dword ptr [esi + 0x170]
00463cf7 cmp word ptr [eax + 0x4a8], 0
00463cff jne 0x463d74
00463d01 call 0x469ee0
00463d06 test al, al
00463d08 je 0x463d26
00463d0a mov edx, dword ptr [esi]
00463d0c mov eax, dword ptr [edx + 0x48]
00463d0f mov ecx, esi
00463d11 call eax
00463d13 cmp word ptr [esi + 0x4c0], 0
00463d1b jne 0x463d26
00463d1d mov word ptr [esi + 0x4be], 0
00463d26 movzx eax, word ptr [esi + 0x13c]
00463d2d cmp ax, 0x32
00463d31 jl 0x463d4f
00463d33 cmp ax, 0x96
00463d37 jge 0x463d4f
00463d39 fldz 
00463d3b fcomp dword ptr [esi + 0xf0]
00463d41 fnstsw ax
00463d43 test ah, 5
00463d46 jp 0x463d4f
00463d48 mov ecx, esi
00463d4a call 0x463890
00463d4f cmp word ptr [esi + 0x13c], 0x12c
00463d58 jge 0x463d6a
00463d5a cmp byte ptr [esi + 0x7ac], 6
00463d61 jg 0x463d6a
00463d63 mov ecx, esi
00463d65 call 0x46cac0
00463d6a mov edx, dword ptr [esi]
00463d6c mov eax, dword ptr [edx + 0x50]
00463d6f mov ecx, esi
00463d71 pop esi
00463d72 jmp eax
00463d74 pop esi
00463d75 ret 