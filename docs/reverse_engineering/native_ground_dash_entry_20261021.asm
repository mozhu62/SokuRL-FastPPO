0048A220 push esi
0048A221 mov esi, ecx
0048A223 mov eax, dword ptr [esi + 0x7c4]
0048A229 test al, 1
0048A22B push edi
0048A22C mov edi, dword ptr [esp + 0xc]
0048A230 je 0x48a23b
0048A232 cmp byte ptr [esi + 0x104], 1
0048A239 je 0x48a26c
0048A23B test al, 2
0048A23D je 0x48a248
0048A23F cmp byte ptr [esi + 0x104], 0xff
0048A246 je 0x48a26c
0048A248 cmp dword ptr [esi + 0x768], 0
0048A24F jbe 0x48a2d0
0048A251 cmp dword ptr [esi + 0x758], 0
0048A258 jne 0x48a2d0
0048A25A movsx eax, byte ptr [esi + 0x104]
0048A261 imul eax, dword ptr [esi + 0x754]
0048A268 test eax, eax
0048A26A jle 0x48a2d0
0048A26C cmp word ptr [esi + 0x13c], 0xcc
0048A275 je 0x48a2d0
0048A277 push 0xc8
0048A27C call 0x489610
0048A281 movsx ecx, ax
0048A284 cmp edi, ecx
0048A286 jg 0x48a2d0
0048A288 movzx ecx, word ptr [esi + 0x13c]
0048A28F cmp cx, 0x12b
0048A294 jle 0x48a2a5
0048A296 mov eax, dword ptr [esi + 0x190]
0048A29C test eax, eax
0048A29E je 0x48a2a5
0048A2A0 cmp eax, 3
0048A2A3 jne 0x48a2ac
0048A2A5 cmp cx, 0x12c
0048A2AA jge 0x48a2d0
0048A2AC fldz 
0048A2AE mov ecx, esi
0048A2B0 fstp dword ptr [esi + 0x12c]
0048A2B6 call 0x46d950
0048A2BB mov edx, dword ptr [esi]
0048A2BD mov eax, dword ptr [edx + 8]
0048A2C0 push 0xc8
0048A2C5 mov ecx, esi
0048A2C7 call eax
0048A2C9 pop edi
0048A2CA mov al, 1
0048A2CC pop esi
0048A2CD ret 8
0048A2D0 mov eax, dword ptr [esi + 0x7c4]
0048A2D6 test al, 2
0048A2D8 je 0x48a2e3
0048A2DA cmp byte ptr [esi + 0x104], 1
0048A2E1 je 0x48a314
0048A2E3 test al, 1
0048A2E5 je 0x48a2f0
0048A2E7 cmp byte ptr [esi + 0x104], 0xff
0048A2EE je 0x48a314
0048A2F0 cmp dword ptr [esi + 0x768], 0
0048A2F7 jbe 0x48a376
0048A2F9 cmp dword ptr [esi + 0x758], 0
0048A300 jne 0x48a376
0048A302 movsx ecx, byte ptr [esi + 0x104]
0048A309 imul ecx, dword ptr [esi + 0x754]
0048A310 test ecx, ecx
0048A312 jge 0x48a376
0048A314 push 0xc9
0048A319 mov ecx, esi
0048A31B call 0x489610
0048A320 movsx edx, ax
0048A323 cmp edi, edx
0048A325 jle 0x48a32e
0048A327 cmp dword ptr [esp + 0x10], 0
0048A32C je 0x48a376
0048A32E movzx ecx, word ptr [esi + 0x13c]
0048A335 cmp cx, 0x12b
0048A33A jle 0x48a34b
0048A33C mov eax, dword ptr [esi + 0x190]
0048A342 test eax, eax
0048A344 je 0x48a34b
0048A346 cmp eax, 3
0048A349 jne 0x48a352
0048A34B cmp cx, 0x12c
0048A350 jge 0x48a376
0048A352 fldz 
0048A354 mov ecx, esi
0048A356 fstp dword ptr [esi + 0x12c]
0048A35C call 0x46d950
0048A361 mov eax, dword ptr [esi]
0048A363 mov edx, dword ptr [eax + 8]
0048A366 push 0xc9
0048A36B mov ecx, esi
0048A36D call edx
0048A36F pop edi
0048A370 mov al, 1
0048A372 pop esi
0048A373 ret 8
0048A376 pop edi
0048A377 xor al, al
0048A379 pop esi
0048A37A ret 8
0048A37D int3 
0048A37E int3 
0048A37F int3 
