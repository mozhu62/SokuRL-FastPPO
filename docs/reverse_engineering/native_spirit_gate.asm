004878c0 cmp word ptr [ecx + 0x49e], 0xc8
004878c9 jl 0x4878f0
004878cb movzx eax, word ptr [ecx + 0x13c]
004878d2 cmp ax, 0x12b
004878d6 jle 0x4878e7
004878d8 mov ecx, dword ptr [ecx + 0x190]
004878de cmp ecx, 3
004878e1 je 0x4878e7
004878e3 test ecx, ecx
004878e5 jne 0x4878ed
004878e7 cmp ax, 0x12c
004878eb jge 0x4878f0
004878ed mov al, 1
004878ef ret 
004878f0 xor al, al
004878f2 ret 
004878f3 int3 
004878f4 int3 
004878f5 int3 
004878f6 int3 
004878f7 int3 
004878f8 int3 
004878f9 int3 
004878fa int3 
004878fb int3 
004878fc int3 
004878fd int3 
004878fe int3 
004878ff int3 
004aecfa ret 
004aecfb mov ebx, dword ptr [esp + 0x10]
004aecff mov ecx, esi
004aed01 call 0x4878c0
004aed06 test al, al
004aed08 je 0x4b02a9
004aed0e test dword ptr [esi + 0x7c8], 0x4000
004aed18 mov edi, 1
004afb1a ret 
004afb1b mov ebx, dword ptr [esp + 0x10]
004afb1f mov ecx, esi
004afb21 call 0x4878c0
004afb26 test al, al
004afb28 je 0x4b02a9
004afb2e test dword ptr [esi + 0x7c8], 0x4000
004afb38 mov edi, 1
004b02da mov edi, 0xc8
004b02df mov eax, dword ptr [esi + 0x798]
004b02e5 test eax, eax
004b02e7 jbe 0x4b02ee
004b02e9 cmp eax, 3
004b02ec jb 0x4b0303
004b02ee cmp dword ptr [esi + 0x760], ebp
004b02f4 je 0x4b0303
004b02f6 cmp dword ptr [esi + 0x780], 0
004b02fd jbe 0x4b0a9e
004b088b call 0x489610
004b0890 cmp bx, ax
004b0893 jg 0x4b08c2
004b0895 cmp word ptr [esi + 0x49e], di
004b089c jl 0x4b08c2
004b089e mov eax, dword ptr [esi]
004b08a0 fldz 
004b095d call 0x489610
004b0962 cmp bx, ax
004b0965 jg 0x4b0a9e
004b096b cmp word ptr [esi + 0x49e], di
004b0972 jl 0x4b0a9e
004b0b39 cmp word ptr [esi + 0x49e], di
004b0b40 jl 0x4ae8f9
004b0c95 cmp word ptr [esi + 0x49e], di
004b0c9c jl 0x4ae8f9
