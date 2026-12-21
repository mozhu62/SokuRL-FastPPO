EXE_SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e
RANGE 487020 4870d7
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
RANGE 46cc90 46d040
0046cc90 sub esp, 0x30
0046cc93 mov eax, dword ptr [0x8943b8]
0046cc98 xor eax, esp
0046cc9a mov dword ptr [esp + 0x2c], eax
0046cc9e mov eax, dword ptr [ecx + 0x7bc]
0046cca4 push ebx
0046cca5 push ebp
0046cca6 push esi
0046cca7 lea esi, [ecx + 0x7b0]
0046ccad push edi
0046ccae mov edi, dword ptr [esi + 0x10]
0046ccb1 add edi, eax
0046ccb3 cmp eax, edi
0046ccb5 mov dword ptr [esp + 0x14], ecx
0046ccb9 jbe 0x46ccc0
0046ccbb call 0x81ff70
0046ccc0 movsx eax, byte ptr [esp + 0x4c]
0046ccc5 mov ecx, dword ptr [esi + 0xc]
0046ccc8 neg eax
0046ccca lea ebp, [eax + edi]
0046cccd mov eax, dword ptr [esi + 0x10]
0046ccd0 add eax, ecx
0046ccd2 cmp ebp, eax
0046ccd4 ja 0x46ccda
0046ccd6 cmp ebp, ecx
0046ccd8 jae 0x46ccdf
0046ccda call 0x81ff70
0046ccdf mov eax, dword ptr [esi + 0xc]
0046cce2 mov ebx, dword ptr [esi + 0x10]
0046cce5 add ebx, eax
0046cce7 cmp eax, ebx
0046cce9 mov dword ptr [esp + 0x18], 0
0046ccf1 mov dword ptr [esp + 0x1c], esi
0046ccf5 mov dword ptr [esp + 0x20], ebp
0046ccf9 mov dword ptr [esp + 0x24], ebx
0046ccfd jbe 0x46cd04
0046ccff call 0x81ff70
0046cd04 mov ecx, dword ptr [esp + 0x14]
0046cd08 xor eax, eax
0046cd0a cmp byte ptr [ecx + 0x104], al
0046cd10 jle 0x46cd4d
0046cd12 movsx edi, byte ptr [esp + 0x48]
0046cd17 test edi, edi
0046cd19 jle 0x46cd7c
0046cd1b mov edx, dword ptr [esp + 0x44]
0046cd1f lea ecx, [esp + 0x28]
0046cd23 sub edx, ecx
0046cd25 mov dword ptr [esp + 0x14], edx
0046cd29 jmp 0x46cd34
0046cd2b jmp 0x46cd30
0046cd2d lea ecx, [ecx]
0046cd30 mov edx, dword ptr [esp + 0x14]
0046cd34 lea ecx, [esp + eax + 0x28]
0046cd38 movsx edx, byte ptr [ecx + edx]
0046cd3c mov dl, byte ptr [edx + 0x883b08]
0046cd42 add eax, 1
0046cd45 cmp eax, edi
0046cd47 mov byte ptr [ecx], dl
0046cd49 jl 0x46cd30
0046cd4b jmp 0x46cd7c
0046cd4d movsx ecx, byte ptr [esp + 0x48]
0046cd52 test ecx, ecx
0046cd54 jle 0x46cd7c
0046cd56 mov edi, dword ptr [esp + 0x44]
0046cd5a lea ecx, [esp + 0x28]
0046cd5e sub edi, ecx
0046cd60 lea ecx, [esp + eax + 0x28]
0046cd64 movsx edx, byte ptr [ecx + edi]
0046cd68 mov dl, byte ptr [edx + 0x883adc]
0046cd6e mov byte ptr [ecx], dl
0046cd70 movsx ecx, byte ptr [esp + 0x48]
0046cd75 add eax, 1
0046cd78 cmp eax, ecx
0046cd7a jl 0x46cd60
0046cd7c mov dword ptr [esp + 0x10], 0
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
RANGE 4ae771 4ae7bf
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
RANGE 4926fe 49275b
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
00492740 cmp word ptr [esi + 0x13e], 0
00492748 jne 0x4a3dcc
0049274e cmp word ptr [esi + 0x140], 3
PATTERN 85b8e4 4e4c4e4c
PATTERN 85b8ec 4e524e52
