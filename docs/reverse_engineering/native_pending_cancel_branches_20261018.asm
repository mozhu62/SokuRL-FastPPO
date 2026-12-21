; action 525 entry 0049e174
0049e174 mov ecx, esi
0049e176 fstp st(0)
0049e178 call 0x487ca0
0049e17d mov byte ptr [esi + 0x18c], 5
0049e184 movzx eax, word ptr [esi + 0x13e]
0049e18b cmp ax, 1
0049e18f jne 0x49e19e
0049e191 cmp dword ptr [esi + 0x144], 0xa
0049e198 jg 0x49d671
0049e19e cmp ax, 2
0049e1a2 jne 0x49e1b1
0049e1a4 cmp dword ptr [esi + 0x144], 0x32
0049e1ab jg 0x49d671
0049e1b1 mov ecx, esi
0049e1b3 call 0x438c60
0049e1b8 test al, al
0049e1ba je 0x49e1c7
0049e1bc mov eax, dword ptr [esi]
0049e1be mov edx, dword ptr [eax + 8]
0049e1c1 push 0
0049e1c3 mov ecx, esi
0049e1c5 call edx
0049e1c7 cmp word ptr [esi + 0x13e], 0
0049e1cf jne 0x4a3dcc
0049e1d5 cmp word ptr [esi + 0x142], 0
0049e1dd jne 0x4a3dcc
0049e1e3 cmp word ptr [esi + 0x140], 7
0049e1eb jne 0x4a3dcc
0049e1f1 push 0x78
0049e1f3 push 0xc8
0049e1f8 mov ecx, esi
0049e1fa call 0x47a9e0
0049e1ff push 0x32
0049e201 mov ecx, esi
0049e203 call 0x487870
0049e208 fldz 
0049e20a mov dword ptr [esi + 0x190], 1
0049e214 fst dword ptr [esp + 0x1a8]
0049e21b fst dword ptr [esp + 0x1ac]
0049e222 push 3
0049e224 fstp dword ptr [esp + 0x1b4]
0049e22b lea edx, [esp + 0x1ac]
0049e232 movzx eax, byte ptr [esi + 0x104]
0049e239 mov ecx, dword ptr [esi + 0x170]
0049e23f push edx
0049e240 push 1
0049e242 fld dword ptr [ecx + 0xf0]
0049e248 push eax
0049e249 fadd qword ptr [0x857968]
0049e24f movsx eax, al
0049e252 fstp dword ptr [esp + 0x28]
0049e256 imul eax, eax, 0x32
0049e259 fld dword ptr [esp + 0x28]
0049e25d sub esp, 8
0049e260 mov dword ptr [esp + 0x30], eax
; action 526 entry 0049e3d3
0049e3d3 mov ecx, esi
0049e3d5 fstp st(0)
0049e3d7 call 0x487ca0
0049e3dc mov byte ptr [esi + 0x18c], 5
0049e3e3 movzx eax, word ptr [esi + 0x13e]
0049e3ea cmp ax, 1
0049e3ee jne 0x49e3fd
0049e3f0 cmp dword ptr [esi + 0x144], 0xa
0049e3f7 jg 0x49d671
0049e3fd cmp ax, 2
0049e401 jne 0x49e410
0049e403 cmp dword ptr [esi + 0x144], 0x32
0049e40a jg 0x49d671
0049e410 mov ecx, esi
0049e412 call 0x438c60
0049e417 test al, al
0049e419 je 0x49e426
0049e41b mov eax, dword ptr [esi]
0049e41d mov edx, dword ptr [eax + 8]
0049e420 push 0
0049e422 mov ecx, esi
0049e424 call edx
0049e426 cmp word ptr [esi + 0x13e], 0
0049e42e jne 0x4a3dcc
0049e434 cmp word ptr [esi + 0x142], 0
0049e43c jne 0x4a3dcc
0049e442 cmp word ptr [esi + 0x140], 7
0049e44a jne 0x4a3dcc
0049e450 push 0x78
0049e452 push 0xc8
0049e457 mov ecx, esi
0049e459 call 0x47a9e0
0049e45e push 0x32
0049e460 mov ecx, esi
0049e462 call 0x487870
0049e467 fld dword ptr [0x85b984]
0049e46d mov dword ptr [esi + 0x190], 1
0049e477 fstp dword ptr [esp + 0x184]
0049e47e fld dword ptr [0x85bbe4]
0049e484 push 3
0049e486 fstp dword ptr [esp + 0x18c]
0049e48d lea ecx, [esp + 0x188]
0049e494 fld dword ptr [0x867860]
0049e49a push ecx
0049e49b fstp dword ptr [esp + 0x194]
0049e4a2 mov eax, dword ptr [esi + 0x170]
0049e4a8 fld dword ptr [eax + 0xf0]
0049e4ae movzx edx, byte ptr [esi + 0x104]
0049e4b5 fadd qword ptr [0x857990]
0049e4bb push 1
0049e4bd push edx
0049e4be sub esp, 8
; action 527 entry 0049e617
0049e617 cmp word ptr [esi + 0x13e], 4
0049e61f fstp st(0)
0049e621 mov ecx, esi
0049e623 jne 0x49e677
0049e625 call 0x487ca0
0049e62a mov byte ptr [esi + 0x18c], 5
0049e631 movzx eax, word ptr [esi + 0x13e]
0049e638 cmp ax, 1
0049e63c jne 0x49e64b
0049e63e cmp dword ptr [esi + 0x144], 0xa
0049e645 jg 0x4957c4
0049e64b cmp ax, 2
0049e64f jne 0x49e6b9
0049e651 cmp dword ptr [esi + 0x144], 0x32
0049e658 jle 0x49e6b9
0049e65a mov edx, dword ptr [esi]
0049e65c fld dword ptr [0x8677a8]
0049e662 mov eax, dword ptr [edx + 0x14]
0049e665 fstp dword ptr [esi + 0x100]
0049e66b mov ecx, esi
0049e66d call eax
0049e66f pop edi
0049e670 pop esi
0049e671 pop ebp
0049e672 pop ebx
0049e673 mov esp, ebp
0049e675 pop ebp
0049e676 ret 
0049e677 fld dword ptr [esi + 0xf8]
0049e67d fsub dword ptr [esi + 0x100]
0049e683 fstp dword ptr [esi + 0xf8]
0049e689 call 0x487ea0
0049e68e test al, al
0049e690 je 0x49e62a
0049e692 mov ecx, esi
0049e694 call 0x4636b0
0049e699 mov ecx, esi
0049e69b call 0x4397f0
0049e6a0 fstp dword ptr [esi + 0xf0]
0049e6a6 mov edx, dword ptr [esi]
0049e6a8 mov eax, dword ptr [edx + 0xc]
0049e6ab push 4
0049e6ad mov ecx, esi
0049e6af call eax
0049e6b1 pop edi
0049e6b2 pop esi
0049e6b3 pop ebp
0049e6b4 pop ebx
0049e6b5 mov esp, ebp
0049e6b7 pop ebp
0049e6b8 ret 
0049e6b9 mov ecx, esi
0049e6bb call 0x438c60
0049e6c0 test al, al
0049e6c2 je 0x49e6cf
0049e6c4 mov edx, dword ptr [esi]
0049e6c6 mov eax, dword ptr [edx + 8]
0049e6c9 push 0
0049e6cb mov ecx, esi
0049e6cd call eax
0049e6cf cmp dword ptr [esi + 0x144], 0
0049e6d6 jne 0x49e6fa
0049e6d8 cmp word ptr [esi + 0x142], 0
0049e6e0 jne 0x49e6fa
0049e6e2 cmp word ptr [esi + 0x140], 0
0049e6ea jne 0x49e6fa
0049e6ec cmp word ptr [esi + 0x13e], 4
0049e6f4 je 0x497aeb
0049e6fa cmp word ptr [esi + 0x13e], 0
; action 523 entry 0049dd92
0049dd92 mov edi, 5
0049dd97 fstp st(0)
0049dd99 cmp word ptr [esi + 0x13e], di
0049dda0 jne 0x49dda9
0049dda2 mov ecx, esi
0049dda4 call 0x487ca0
0049dda9 mov byte ptr [esi + 0x18c], 1
0049ddb0 movzx eax, word ptr [esi + 0x13e]
0049ddb7 cmp ax, di
0049ddba jge 0x49ddef
0049ddbc cmp ax, 4
0049ddc0 jne 0x49dde0
0049ddc2 fld dword ptr [0x85bc6c]
0049ddc8 fstp dword ptr [esi + 0x100]
0049ddce fld dword ptr [esi + 0xf8]
0049ddd4 fsub qword ptr [0x85b848]
0049ddda fstp dword ptr [esi + 0xf8]
0049dde0 mov ecx, esi
0049dde2 call 0x487ea0
0049dde7 test al, al
0049dde9 jne 0x49d9f7
0049ddef cmp word ptr [esi + 0x13e], 3
0049ddf7 jne 0x49e116
0049ddfd cmp dword ptr [esi + 0x144], 0
0049de04 jne 0x49e116
0049de0a push 0x78
0049de0c push 0xc8
0049de11 mov ecx, esi
0049de13 call 0x47a9e0
0049de18 push 0x32
0049de1a mov ecx, esi
0049de1c mov dword ptr [esi + 0x190], 1
0049de26 call 0x487870
0049de2b fldz 
0049de2d fst dword ptr [esp + 0xa0]
0049de34 push 3
0049de36 fld dword ptr [0x85b830]
0049de3c lea ecx, [esp + 0xa4]
0049de43 fstp dword ptr [esp + 0xa8]
0049de4a push ecx
0049de4b push 1
0049de4d mov ecx, esi
0049de4f fstp dword ptr [esp + 0xb4]
0049de56 movzx eax, byte ptr [esi + 0x104]
0049de5d fld dword ptr [esi + 0xf0]
0049de63 movsx edx, al
0049de66 fadd qword ptr [0x8581e0]
0049de6c imul edx, edx, 0x2b
0049de6f fstp dword ptr [esp + 0x24]
0049de73 fld dword ptr [esp + 0x24]
0049de77 push eax
0049de78 sub esp, 8
0049de7b mov dword ptr [esp + 0x30], edx
; Ground dash action 200
004925bd mov ecx, esi
004925bf call 0x487ca0
004925c4 fld dword ptr [0x867810]
004925ca mov byte ptr [esi + 0x49a], 1
004925d1 fcom dword ptr [esi + 0xf4]
004925d7 fnstsw ax
004925d9 test ah, 5
004925dc jp 0x492609
004925de fld dword ptr [esi + 0xf4]
004925e4 fsub qword ptr [0x8677a0]
004925ea fstp dword ptr [esp + 0x30]
004925ee fld dword ptr [esp + 0x30]
004925f2 fst dword ptr [esi + 0xf4]
004925f8 fcomp st(1)
004925fa fnstsw ax
004925fc test ah, 5
004925ff jp 0x492609
00492601 fstp dword ptr [esi + 0xf4]
00492607 jmp 0x49260b
00492609 fstp st(0)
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
00492740 cmp word ptr [esi + 0x13e], 0
00492748 jne 0x4a3dcc
0049274e cmp word ptr [esi + 0x140], 3
00492756 jne 0x4a3dcc
0049275c cmp word ptr [esi + 0x142], 0
00492764 jne 0x4a3dcc
0049276a fld dword ptr [0x85bc60]
00492770 push ecx
00492771 mov ecx, esi
00492773 fstp dword ptr [esp]
00492776 call 0x487740
0049277b fld dword ptr [esi + 0xf0]
00492781 movzx eax, byte ptr [esi + 0x104]
00492788 fadd qword ptr [0x857938]
0049278e push edi
0049278f push eax
00492790 fstp dword ptr [esp + 0x1c]
00492794 movsx eax, al
00492797 fld dword ptr [esp + 0x1c]
0049279b lea ecx, [eax + eax*4]
0049279e sub esp, 8
004927a1 shl ecx, 4
004927a4 mov dword ptr [esp + 0x24], ecx
004927a8 fstp dword ptr [esp + 4]
004927ac mov ecx, esi
004927ae fild dword ptr [esp + 0x24]
004927b2 fadd dword ptr [esi + 0xec]
004927b8 fstp dword ptr [esp + 0x24]
004927bc fld dword ptr [esp + 0x24]
004927c0 fstp dword ptr [esp]
004927c3 push 0x7d
004927c5 call 0x438ce0
004927ca fld dword ptr [esi + 0xf0]
004927d0 fadd qword ptr [0x857938]
004927d6 movzx edx, byte ptr [esi + 0x104]
004927dd push edi
004927de push edx
004927df fstp dword ptr [esp + 0x1c]
004927e3 sub esp, 8
004927e6 fld dword ptr [esp + 0x24]
004927ea mov ecx, esi
004927ec fstp dword ptr [esp + 4]
004927f0 fld dword ptr [esi + 0xec]
004927f6 fstp dword ptr [esp]
004927f9 push 0x7e
004927fb call 0x438ce0
00492800 push 0x1f
00492802 mov ecx, esi
00492804 call 0x439490
00492809 pop edi
0049280a pop esi
0049280b pop ebp
0049280c pop ebx
0049280d mov esp, ebp
0049280f pop ebp
00492810 ret 
00492811 movzx eax, word ptr [esi + 0x13e]
00492818 test ax, ax
0049281b je 0x492823
0049281d cmp ax, 3
00492821 jne 0x49282f
00492823 mov ecx, esi
00492825 call 0x487ca0
0049282a mov edx, 1
0049282f movzx eax, word ptr [esi + 0x13e]
00492836 cmp ax, dx
00492839 je 0x492841
0049283b cmp ax, 2
0049283f jne 0x492853
00492841 fld dword ptr [esi + 0xf8]
00492847 fsub qword ptr [0x8677a0]
00487fd0 cmp dword ptr [esi + 0x526], ebx
00487fd6 jle 0x487fea
00487fd8 cmp word ptr [esi + 0x4a8], bx
00487fdf jne 0x487fea
00487fe1 mov byte ptr [esi + 0x80d], 1
00487fe8 jmp 0x487ff8
00487fea cmp dword ptr [esi + 0x814], ebx
00487ff0 jg 0x487ff8
00487ff2 mov byte ptr [esi + 0x80d], bl
00487ff8 mov edx, dword ptr [esi + 0x170]
00487ffe movzx eax, word ptr [edx + 0x13c]
00488005 cmp ax, 0x258
00488009 jl 0x48801a
0048800b cmp ax, 0x2b1
0048800f jg 0x48801a
00488011 mov byte ptr [esi + 0x80e], 1
00488018 jmp 0x488020
0048801a mov byte ptr [esi + 0x80e], bl
00488020 movzx ecx, word ptr [esi + 0x13c]
00488027 cmp cx, 0x258
0048802c jl 0x48803e
0048802e cmp cx, 0x2b1
; air dash action 202
00492a7a fld dword ptr [esi + 0xf8]
00492a80 mov ecx, esi
00492a82 fsub dword ptr [esi + 0x100]
00492a88 fstp dword ptr [esi + 0xf8]
00492a8e call 0x487ea0
00492a93 test al, al
00492a95 je 0x492abe
00492a97 mov ecx, esi
00492a99 call 0x4636b0
00492a9e mov ecx, esi
00492aa0 call 0x4397f0
00492aa5 fstp dword ptr [esi + 0xf0]
00492aab mov eax, dword ptr [esi]
00492aad mov edx, dword ptr [eax + 8]
00492ab0 push 0xa
00492ab2 mov ecx, esi
00492ab4 call edx
00492ab6 pop edi
00492ab7 pop esi
00492ab8 pop ebp
00492ab9 pop ebx
00492aba mov esp, ebp
00492abc pop ebp
00492abd ret 
00492abe cmp word ptr [esi + 0x13e], 1
00492ac6 jne 0x492b67
00492acc mov eax, dword ptr [esi + 0x144]
00492ad2 cdq 
00492ad3 mov ecx, 5
00492ad8 idiv ecx
00492ada test edx, edx
00492adc jne 0x492b67
00492ae2 fld dword ptr [esi + 0xec]
00492ae8 movzx edx, byte ptr [esi + 0x104]
00492aef fadd qword ptr [0x857990]
00492af5 push 1
00492af7 push edx
00492af8 fstp qword ptr [esp + 0x20]
00492afc call 0x4098d0
00492b01 xor edx, edx
00492b03 mov ecx, 0xc8
00492b08 div ecx
00492b0a test edx, edx
00492b0c mov dword ptr [esp + 0x28], edx
00492b10 fild dword ptr [esp + 0x28]
00492b14 jge 0x492b1c
00492b16 fadd dword ptr [0x871554]
00492b1c fadd dword ptr [esi + 0xf0]
00492b22 push ecx
00492b23 fstp dword ptr [esp + 0x20]
00492b27 fld dword ptr [esp + 0x20]
00492b2b fstp dword ptr [esp]
00492b2e call 0x4098d0
00492b33 xor edx, edx
00492b35 mov ecx, 0x64
00492b3a div ecx
00492b3c test edx, edx
00492b3e mov dword ptr [esp + 0x2c], edx
00492b42 fild dword ptr [esp + 0x2c]
00492b46 jge 0x492b4e
00492b48 fadd dword ptr [0x871554]
00492b4e fsubr qword ptr [esp + 0x24]
00492b52 push ecx
00492b53 mov ecx, esi
00492b55 fstp dword ptr [esp + 0x24]
00492b59 fld dword ptr [esp + 0x24]
00492b5d fstp dword ptr [esp]
00492b60 push 0x7c
00492b62 call 0x438ce0
00492b67 mov ecx, esi
00492b69 call 0x438c60
00492b6e cmp word ptr [esi + 0x13e], 0
00492b76 jne 0x492c5a
00492b7c cmp word ptr [esi + 0x140], 3
00492b84 jne 0x492c5a
00492b8a cmp word ptr [esi + 0x142], 0
00492b92 jne 0x492c5a
00492b98 fld dword ptr [0x86782c]
00492b9e push ecx
00492b9f mov ecx, esi
00492ba1 fstp dword ptr [esp]
00492ba4 mov word ptr [esi + 0x7d0], 0
00492bad call 0x487740
00492bb2 fld dword ptr [0x867860]
00492bb8 fstp dword ptr [esi + 0xf8]
00492bbe push 1
00492bc0 fld dword ptr [0x85bc58]
00492bc6 mov ecx, esi
00492bc8 fstp dword ptr [esi + 0x100]
00492bce movzx eax, byte ptr [esi + 0x104]
00492bd5 fld dword ptr [esi + 0xf0]
00492bdb push eax
00492bdc fadd qword ptr [0x85bc50]
00492be2 movsx eax, al
00492be5 fstp dword ptr [esp + 0x1c]
00492be9 lea edx, [eax + eax*4]
00492bec fld dword ptr [esp + 0x1c]
00492bf0 sub esp, 8
00492bf3 shl edx, 4
00492bf6 mov dword ptr [esp + 0x24], edx
00492bfa fstp dword ptr [esp + 4]
00492bfe fild dword ptr [esp + 0x24]
00492c02 fadd dword ptr [esi + 0xec]
00492c08 fstp dword ptr [esp + 0x24]
00492c0c fld dword ptr [esp + 0x24]
00492c10 fstp dword ptr [esp]
00492c13 push 0x7d
00492c15 call 0x438ce0
00492c1a fld dword ptr [esi + 0xf0]
00492c20 fadd qword ptr [0x85bc50]
00492c26 movzx eax, byte ptr [esi + 0x104]
00492c2d push 1
00492c2f push eax
00492c30 fstp dword ptr [esp + 0x1c]
00492c34 sub esp, 8
00492c37 fld dword ptr [esp + 0x24]
00492c3b mov ecx, esi
00492c3d fstp dword ptr [esp + 4]
00492c41 fld dword ptr [esi + 0xec]
00492c47 fstp dword ptr [esp]
00492c4a push 0x7e
00492c4c call 0x438ce0
00492c51 push 0x1f
00492c53 mov ecx, esi
00492c55 call 0x439490
00492c5a cmp dword ptr [esi + 0x144], 0
00492c61 jne 0x4a3dcc