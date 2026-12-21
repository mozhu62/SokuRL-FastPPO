; EXE SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e
RANGE 004b0ca2 004b0d72
004b0ca2 movzx ecx, word ptr [esi + 0x13c]
004b0ca9 cmp cx, 0x12b
004b0cae jle 0x4b0cbf
004b0cb0 mov eax, dword ptr [esi + 0x190]
004b0cb6 test eax, eax
004b0cb8 je 0x4b0cbf
004b0cba cmp eax, 3
004b0cbd jne 0x4b0cca
004b0cbf cmp cx, 0x12c
004b0cc4 jge 0x4ae8f9
004b0cca cmp dword ptr [esi + 0x758], 0
004b0cd1 jg 0x4b0cdc
004b0cd3 cmp dword ptr [esi + 0x778], 0
004b0cda jle 0x4b0d11
004b0cdc push 0x1a0
004b0ce1 mov ecx, esi
004b0ce3 call 0x489610
004b0ce8 cmp bx, ax
004b0ceb jg 0x4b0d11
004b0ced mov eax, dword ptr [esi]
004b0cef fldz 
004b0cf1 mov edx, dword ptr [eax + 8]
004b0cf4 fstp dword ptr [esi + 0x12c]
004b0cfa push 0x1a0
004b0cff mov ecx, esi
004b0d01 call edx
004b0d03 pop ebp
004b0d04 pop edi
004b0d05 mov ecx, esi
004b0d07 pop esi
004b0d08 pop ebx
004b0d09 add esp, 8
004b0d0c jmp 0x46cac0
004b0d11 push 0x19e
004b0d16 mov ecx, esi
004b0d18 call 0x489610
004b0d1d cmp bx, ax
004b0d20 jg 0x4ae8f9
004b0d26 movzx ecx, word ptr [esi + 0x13c]
004b0d2d cmp cx, 0x12b
004b0d32 jle 0x4b0d43
004b0d34 mov eax, dword ptr [esi + 0x190]
004b0d3a test eax, eax
004b0d3c je 0x4b0d43
004b0d3e cmp eax, 3
004b0d41 jne 0x4b0d4e
004b0d43 cmp cx, 0x12c
004b0d48 jge 0x4ae8f9
004b0d4e mov eax, dword ptr [esi]
004b0d50 fldz 
004b0d52 mov edx, dword ptr [eax + 8]
004b0d55 fstp dword ptr [esi + 0x12c]
004b0d5b push 0x19e
004b0d60 mov ecx, esi
004b0d62 call edx
004b0d64 pop ebp
004b0d65 pop edi
004b0d66 mov ecx, esi
004b0d68 pop esi
004b0d69 pop ebx
004b0d6a add esp, 8
004b0d6d jmp 0x46cac0
RANGE 00487020 0048719a
00487020 push esi
00487021 push 0xf
00487023 mov esi, ecx
00487025 push 4
00487027 push 0x85b8ec
0048702c mov dword ptr [esi + 0x7c4], 0
00487036 mov dword ptr [esi + 0x7c8], 0
00487040 call 0x46cc90
00487045 test al, al
00487047 je 0x487050
00487049 or dword ptr [esi + 0x7c4], 1
00487050 push 0xf
00487052 push 4
00487054 push 0x85b8e4
00487059 mov ecx, esi
0048705b call 0x46cc90
00487060 test al, al
00487062 je 0x48706b
00487064 or dword ptr [esi + 0x7c4], 2
0048706b push 0x14
0048706d push 3
0048706f push 0x85b8e0
00487074 mov ecx, esi
00487076 call 0x46cc90
0048707b test al, al
0048707d je 0x487086
0048707f or dword ptr [esi + 0x7c4], 0x10
00487086 push 0x14
00487088 push 3
0048708a push 0x85b8dc
0048708f mov ecx, esi
00487091 call 0x46cc90
00487096 test al, al
00487098 je 0x4870a1
0048709a or dword ptr [esi + 0x7c4], 8
004870a1 push 0x14
004870a3 push 3
004870a5 push 0x85b8d8
004870aa mov ecx, esi
004870ac call 0x46cc90
004870b1 test al, al
004870b3 je 0x4870bc
004870b5 or dword ptr [esi + 0x7c4], 4
004870bc push 0xf
004870be push 2
004870c0 push 0x85b8d4
004870c5 mov ecx, esi
004870c7 call 0x46cc90
004870cc test al, al
004870ce je 0x4870d7
004870d0 or dword ptr [esi + 0x7c4], 0x20
004870d7 push 0xf
004870d9 push 4
004870db push 0x85b8cc
004870e0 mov ecx, esi
004870e2 call 0x46cc90
004870e7 test al, al
004870e9 je 0x4870fe
004870eb movzx ecx, al
004870ee sub ecx, 1
004870f1 mov eax, 0x1000
004870f6 shl eax, cl
004870f8 or dword ptr [esi + 0x7c8], eax
004870fe push 0xf
00487100 push 4
00487102 push 0x85b8c4
00487107 mov ecx, esi
00487109 call 0x46cc90
0048710e test al, al
00487110 je 0x487125
00487112 movzx ecx, al
00487115 sub ecx, 1
00487118 mov edx, 0x10
0048711d shl edx, cl
0048711f or dword ptr [esi + 0x7c8], edx
00487125 push 0xf
00487127 push 4
00487129 push 0x85b8bc
0048712e mov ecx, esi
00487130 call 0x46cc90
00487135 test al, al
00487137 je 0x48714c
00487139 movzx ecx, al
0048713c sub ecx, 1
0048713f mov eax, 0x10000
00487144 shl eax, cl
00487146 or dword ptr [esi + 0x7c8], eax
0048714c push 0xf
0048714e push 4
00487150 push 0x85b8b4
00487155 mov ecx, esi
00487157 call 0x46cc90
0048715c test al, al
0048715e je 0x487173
00487160 movzx ecx, al
00487163 sub ecx, 1
00487166 mov edx, 0x100
0048716b shl edx, cl
0048716d or dword ptr [esi + 0x7c8], edx
00487173 push 0xf
00487175 push 4
00487177 push 0x85b8ac
0048717c mov ecx, esi
0048717e call 0x46cc90
00487183 test al, al
00487185 je 0x48719a
00487187 movzx ecx, al
0048718a sub ecx, 1
0048718d mov eax, 1
00487192 shl eax, cl
00487194 or dword ptr [esi + 0x7c8], eax
RANGE 0046cd84 0046d04e
0046cd84 cmp esi, esi
0046cd86 je 0x46cd8d
0046cd88 call 0x81ff70
0046cd8d cmp ebp, ebx
0046cd8f je 0x46d039
0046cd95 mov eax, dword ptr [esp + 0x10]
0046cd99 mov al, byte ptr [esp + eax + 0x28]
0046cd9d mov edi, ebp
0046cd9f shr edi, 3
0046cda2 cmp al, 0xb
0046cda4 jne 0x46cdd8
0046cda6 mov ecx, dword ptr [esi + 0x10]
0046cda9 add ecx, dword ptr [esi + 0xc]
0046cdac mov ebx, ebp
0046cdae and ebx, 7
0046cdb1 cmp ebp, ecx
0046cdb3 jb 0x46cdba
0046cdb5 call 0x81ff70
0046cdba mov eax, dword ptr [esi + 8]
0046cdbd cmp eax, edi
0046cdbf ja 0x46cdc3
0046cdc1 sub edi, eax
0046cdc3 mov edx, dword ptr [esi + 4]
0046cdc6 mov eax, dword ptr [edx + edi*4]
0046cdc9 test byte ptr [eax + ebx*2], 8
0046cdcd je 0x46cfd5
0046cdd3 jmp 0x46cf1b
0046cdd8 cmp al, 0x10
0046cdda jae 0x46cee1
0046cde0 mov edx, dword ptr [esi + 0x10]
0046cde3 add edx, dword ptr [esi + 0xc]
0046cde6 mov ecx, ebp
0046cde8 and ecx, 7
0046cdeb cmp ebp, edx
0046cded mov ebx, edi
0046cdef mov dword ptr [esp + 0x14], ecx
0046cdf3 jb 0x46cdfe
0046cdf5 call 0x81ff70
0046cdfa mov ecx, dword ptr [esp + 0x14]
0046cdfe mov eax, dword ptr [esi + 8]
0046ce01 cmp eax, ebx
0046ce03 ja 0x46ce07
0046ce05 sub ebx, eax
0046ce07 mov eax, dword ptr [esi + 4]
0046ce0a mov edx, dword ptr [eax + ebx*4]
0046ce0d mov dl, byte ptr [edx + ecx*2]
0046ce10 mov eax, dword ptr [esp + 0x10]
0046ce14 and dl, 0xf
0046ce17 cmp dl, byte ptr [esp + eax + 0x28]
0046ce1b jne 0x46cea8
0046ce21 movsx edi, byte ptr [esp + 0x48]
0046ce26 add eax, 1
0046ce29 cmp eax, edi
0046ce2b mov dword ptr [esp + 0x10], eax
0046ce2f je 0x46ce77
0046ce31 mov bl, byte ptr [esp + eax + 0x28]
0046ce35 cmp bl, 0x10
0046ce38 jb 0x46cfd5
0046ce3e add eax, 1
0046ce41 cmp eax, edi
0046ce43 mov dword ptr [esp + 0x14], eax
0046ce47 jne 0x46cfd5
0046ce4d lea ecx, [esp + 0x18]
0046ce51 call 0x42a950
0046ce56 cmp bl, 0xf0
0046ce59 je 0x46ce8e
0046ce5b mov al, byte ptr [eax]
0046ce5d and al, 0xf0
0046ce5f cmp al, bl
0046ce61 jne 0x46cfd5
0046ce67 mov eax, dword ptr [esp + 0x14]
0046ce6b cmp eax, edi
0046ce6d mov dword ptr [esp + 0x10], eax
0046ce71 jne 0x46cfd5
0046ce77 pop edi
0046ce78 pop esi
0046ce79 pop ebp
0046ce7a mov al, 1
0046ce7c pop ebx
0046ce7d mov ecx, dword ptr [esp + 0x2c]
0046ce81 xor ecx, esp
0046ce83 call 0x81fb35
0046ce88 add esp, 0x30
0046ce8b ret 0xc
0046ce8e test byte ptr [eax], 0xf0
0046ce91 je 0x46cfd5
0046ce97 lea ecx, [esp + 0x18]
0046ce9b call 0x42a950
0046cea0 test byte ptr [eax], 0x10
0046cea3 jmp 0x46cfa5
0046cea8 mov edx, dword ptr [esi + 0x10]
0046ceab add edx, dword ptr [esi + 0xc]
0046ceae cmp ebp, edx
0046ceb0 jb 0x46cebb
0046ceb2 call 0x81ff70
0046ceb7 mov ecx, dword ptr [esp + 0x14]
0046cebb mov eax, dword ptr [esi + 8]
0046cebe cmp eax, edi
0046cec0 ja 0x46cec4
0046cec2 sub edi, eax
0046cec4 mov eax, dword ptr [esi + 4]
0046cec7 mov edx, dword ptr [eax + edi*4]
0046ceca test byte ptr [edx + ecx*2], 0xf0
0046cece je 0x46cfd5
0046ced4 mov dword ptr [esp + 0x10], 0
0046cedc jmp 0x46cfd5
0046cee1 cmp al, 0xf0
0046cee3 je 0x46cf38
0046cee5 mov eax, dword ptr [esi + 0x10]
0046cee8 add eax, dword ptr [esi + 0xc]
0046ceeb mov ebx, ebp
0046ceed and ebx, 7
0046cef0 cmp ebp, eax
0046cef2 jb 0x46cef9
0046cef4 call 0x81ff70
0046cef9 mov eax, dword ptr [esi + 8]
0046cefc cmp eax, edi
0046cefe ja 0x46cf02
0046cf00 sub edi, eax
0046cf02 mov ecx, dword ptr [esi + 4]
0046cf05 mov edx, dword ptr [ecx + edi*4]
0046cf08 mov al, byte ptr [edx + ebx*2]
0046cf0b mov ecx, dword ptr [esp + 0x10]
0046cf0f and al, 0xf0
0046cf11 cmp al, byte ptr [esp + ecx + 0x28]
0046cf15 jne 0x46cfd5
0046cf1b mov eax, dword ptr [esp + 0x10]
0046cf1f movsx ecx, byte ptr [esp + 0x48]
0046cf24 add eax, 1
0046cf27 cmp eax, ecx
0046cf29 mov dword ptr [esp + 0x10], eax
0046cf2d je 0x46ce77
0046cf33 jmp 0x46cfd5
0046cf38 mov edx, dword ptr [esi + 0x10]
0046cf3b add edx, dword ptr [esi + 0xc]
0046cf3e mov ecx, ebp
0046cf40 and ecx, 7
0046cf43 cmp ebp, edx
0046cf45 mov ebx, edi
0046cf47 mov dword ptr [esp + 0x14], ecx
0046cf4b jb 0x46cf56
0046cf4d call 0x81ff70
0046cf52 mov ecx, dword ptr [esp + 0x14]
0046cf56 mov eax, dword ptr [esi + 8]
0046cf59 cmp eax, ebx
0046cf5b ja 0x46cf5f
0046cf5d sub ebx, eax
0046cf5f mov eax, dword ptr [esi + 4]
0046cf62 mov edx, dword ptr [eax + ebx*4]
0046cf65 test byte ptr [edx + ecx*2], 0xf0
0046cf69 je 0x46cfd5
0046cf6b mov eax, dword ptr [esp + 0x10]
0046cf6f movsx edx, byte ptr [esp + 0x48]
0046cf74 add eax, 1
0046cf77 cmp eax, edx
0046cf79 mov dword ptr [esp + 0x10], eax
0046cf7d jne 0x46cfd5
0046cf7f mov eax, dword ptr [esi + 0x10]
0046cf82 add eax, dword ptr [esi + 0xc]
0046cf85 cmp ebp, eax
0046cf87 jb 0x46cf92
0046cf89 call 0x81ff70
0046cf8e mov ecx, dword ptr [esp + 0x14]
0046cf92 mov eax, dword ptr [esi + 8]
0046cf95 cmp eax, edi
0046cf97 ja 0x46cf9b
0046cf99 sub edi, eax
0046cf9b mov edx, dword ptr [esi + 4]
0046cf9e mov eax, dword ptr [edx + edi*4]
0046cfa1 test byte ptr [eax + ecx*2], 0x10
0046cfa5 jne 0x46ce77
0046cfab lea ecx, [esp + 0x18]
0046cfaf call 0x42a950
0046cfb4 test byte ptr [eax], 0x20
0046cfb7 jne 0x46cff4
0046cfb9 lea ecx, [esp + 0x18]
0046cfbd call 0x42a950
0046cfc2 test byte ptr [eax], 0x40
0046cfc5 jne 0x46d00b
0046cfc7 lea ecx, [esp + 0x18]
0046cfcb call 0x42a950
0046cfd0 test byte ptr [eax], 0x80
0046cfd3 jne 0x46d022
0046cfd5 mov ecx, dword ptr [esi + 0x10]
0046cfd8 add ecx, dword ptr [esi + 0xc]
0046cfdb cmp ebp, ecx
0046cfdd jb 0x46cfe4
0046cfdf call 0x81ff70
0046cfe4 mov ebx, dword ptr [esp + 0x24]
0046cfe8 add ebp, 1
0046cfeb mov dword ptr [esp + 0x20], ebp
0046cfef jmp 0x46cd84
0046cff4 pop edi
0046cff5 pop esi
0046cff6 pop ebp
0046cff7 mov al, 2
0046cff9 pop ebx
0046cffa mov ecx, dword ptr [esp + 0x2c]
0046cffe xor ecx, esp
0046d000 call 0x81fb35
0046d005 add esp, 0x30
0046d008 ret 0xc
0046d00b pop edi
0046d00c pop esi
0046d00d pop ebp
0046d00e mov al, 3
0046d010 pop ebx
0046d011 mov ecx, dword ptr [esp + 0x2c]
0046d015 xor ecx, esp
0046d017 call 0x81fb35
0046d01c add esp, 0x30
0046d01f ret 0xc
0046d022 pop edi
0046d023 pop esi
0046d024 pop ebp
0046d025 mov al, 4
0046d027 pop ebx
0046d028 mov ecx, dword ptr [esp + 0x2c]
0046d02c xor ecx, esp
0046d02e call 0x81fb35
0046d033 add esp, 0x30
0046d036 ret 0xc
0046d039 mov ecx, dword ptr [esp + 0x3c]
0046d03d pop edi
0046d03e pop esi
0046d03f pop ebp
0046d040 pop ebx
0046d041 xor ecx, esp
0046d043 xor al, al
0046d045 call 0x81fb35
0046d04a add esp, 0x30
RANGE 004aed0e 004aed99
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
RANGE 004af261 004af2db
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
