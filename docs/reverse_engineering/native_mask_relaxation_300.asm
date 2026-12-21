; EXE SHA256 f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e
; ACTION 402 RANGE 004965D7 004967B5
004965D7 mov ecx, esi
004965D9 fstp st(0)
004965DB call 0x487ca0
004965E0 movzx eax, word ptr [esi + 0x7d0]
004965E7 test ax, ax
004965EA jle 0x496626
004965EC add eax, 1
004965EF mov word ptr [esi + 0x7d0], ax
004965F6 cmp word ptr [esi + 0x7d8], 0
004965FE je 0x496626
00496600 movsx eax, ax
00496603 cdq 
00496604 mov ecx, 3
00496609 idiv ecx
0049660B cmp edx, 1
0049660E jne 0x496626
00496610 movzx eax, word ptr [esi + 0x7d2]
00496617 cmp ax, 5
0049661B jge 0x496626
0049661D add eax, edx
0049661F mov word ptr [esi + 0x7d2], ax
00496626 mov edi, 2
0049662B cmp word ptr [esi + 0x13e], di
00496632 jne 0x496641
00496634 cmp dword ptr [esi + 0x144], 0xa
0049663B jg 0x4957c4
00496641 mov ecx, esi
00496643 call 0x438c60
00496648 test al, al
0049664A je 0x496656
0049664C mov edx, dword ptr [esi]
0049664E mov eax, dword ptr [edx + 8]
00496651 push edi
00496652 mov ecx, esi
00496654 call eax
00496656 cmp dword ptr [esi + 0x144], 0
0049665D jne 0x4a3dcc
00496663 cmp word ptr [esi + 0x142], 0
0049666B jne 0x49676c
00496671 cmp word ptr [esi + 0x140], 0
00496679 jne 0x49676c
0049667F cmp word ptr [esi + 0x13e], di
00496686 jne 0x49676c
0049668C push 0x1e
0049668E mov ecx, esi
00496690 mov dword ptr [esi + 0x190], 1
0049669A call 0x487870
0049669F fldz 
004966A1 fst dword ptr [esp + 0x314]
004966A8 push 3
004966AA fst dword ptr [esp + 0x31c]
004966B1 lea ecx, [esp + 0x318]
004966B8 fstp dword ptr [esp + 0x320]
004966BF push ecx
004966C0 movzx eax, byte ptr [esi + 0x104]
004966C7 fld dword ptr [esi + 0xf0]
004966CD movsx edx, al
004966D0 imul edx, edx, 0x5e
004966D3 push ebp
004966D4 push eax
004966D5 sub esp, 8
004966D8 mov dword ptr [esp + 0x2c], edx
004966DC mov ecx, esi
004966DE fstp dword ptr [esp + 4]
004966E2 fild dword ptr [esp + 0x2c]
004966E6 fadd dword ptr [esi + 0xec]
004966EC fstp dword ptr [esp + 0x2c]
004966F0 fld dword ptr [esp + 0x2c]
004966F4 fstp dword ptr [esp]
004966F7 push 0x327
004966FC call 0x46eb30
00496701 fld1 
00496703 fstp dword ptr [esp + 0x31c]
0049670A push 3
0049670C movzx eax, byte ptr [esi + 0x104]
00496713 fld dword ptr [esi + 0xf0]
00496719 movsx edx, al
0049671C imul edx, edx, 0x5e
0049671F lea ecx, [esp + 0x318]
00496726 push ecx
00496727 push ebp
00496728 push eax
00496729 sub esp, 8
0049672C mov dword ptr [esp + 0x2c], edx
00496730 mov ecx, esi
00496732 fstp dword ptr [esp + 4]
00496736 fild dword ptr [esp + 0x2c]
0049673A fadd dword ptr [esi + 0xec]
00496740 fstp dword ptr [esp + 0x2c]
00496744 fld dword ptr [esp + 0x2c]
00496748 fstp dword ptr [esp]
0049674B push 0x327
00496750 call 0x46eb30
00496755 push 1
00496757 mov ecx, esi
00496759 call 0x464980
0049675E push 0x2d
00496760 push 0xc8
00496765 mov ecx, esi
00496767 call 0x47a9e0
0049676C cmp dword ptr [esi + 0x144], 0
00496773 jne 0x4a3dcc
00496779 cmp word ptr [esi + 0x142], 0
00496781 jne 0x4a3dcc
00496787 cmp word ptr [esi + 0x140], 0
0049678F jne 0x4a3dcc
00496795 cmp word ptr [esi + 0x13e], 4
0049679D jne 0x4a3dcc
004967A3 mov eax, dword ptr [esi]
004967A5 mov edx, dword ptr [eax + 8]
004967A8 push edi
004967A9 mov ecx, esi
004967AB call edx
004967AD pop edi
004967AE pop esi
004967AF pop ebp
004967B0 pop ebx
004967B1 mov esp, ebp
004967B3 pop ebp
004967B4 ret 
; ACTION 412 RANGE 004978C9 00497A2D
004978C9 mov ecx, esi
004978CB fstp st(0)
004978CD call 0x487ca0
004978D2 cmp dword ptr [esi + 0x764], 0
004978D9 jne 0x4978e2
004978DB mov byte ptr [esi + 0x7f4], 0
004978E2 mov ecx, esi
004978E4 call 0x438c60
004978E9 test al, al
004978EB je 0x4978f8
004978ED mov eax, dword ptr [esi]
004978EF mov edx, dword ptr [eax + 8]
004978F2 push 0
004978F4 mov ecx, esi
004978F6 call edx
004978F8 cmp dword ptr [esi + 0x144], 0
004978FF jne 0x497923
00497901 cmp word ptr [esi + 0x142], 0
00497909 jne 0x497923
0049790B cmp word ptr [esi + 0x140], 0
00497913 jne 0x497923
00497915 cmp word ptr [esi + 0x13e], 3
0049791D je 0x493bf9
00497923 cmp word ptr [esi + 0x13e], 0
0049792B jne 0x497a01
00497931 cmp word ptr [esi + 0x140], 5
00497939 jne 0x497a01
0049793F cmp word ptr [esi + 0x142], 0
00497947 jne 0x497a01
0049794D push 0x3c
0049794F push 0xc8
00497954 mov ecx, esi
00497956 call 0x47a9e0
0049795B push 0x32
0049795D mov ecx, esi
0049795F mov dword ptr [esi + 0x190], 1
00497969 call 0x487870
0049796E push 3
00497970 mov ecx, esi
00497972 call 0x464980
00497977 fldz 
00497979 fst dword ptr [esp + 0x2ec]
00497980 push 3
00497982 fst dword ptr [esp + 0x2f4]
00497989 lea eax, [esp + 0x2f0]
00497990 fstp dword ptr [esp + 0x2f8]
00497997 push eax
00497998 movzx ecx, byte ptr [esi + 0x104]
0049799F fld dword ptr [esi + 0xf0]
004979A5 push ebp
004979A6 push ecx
004979A7 sub esp, 8
004979AA mov ecx, esi
004979AC fstp dword ptr [esp + 4]
004979B0 fld dword ptr [esi + 0xec]
004979B6 fstp dword ptr [esp]
004979B9 push 0x328
004979BE call 0x46eb30
004979C3 fld1 
004979C5 push 3
004979C7 fstp dword ptr [esp + 0x2f8]
004979CE movzx eax, byte ptr [esi + 0x104]
004979D5 fld dword ptr [esi + 0xf0]
004979DB lea edx, [esp + 0x2f0]
004979E2 push edx
004979E3 push ebp
004979E4 push eax
004979E5 sub esp, 8
004979E8 mov ecx, esi
004979EA fstp dword ptr [esp + 4]
004979EE fld dword ptr [esi + 0xec]
004979F4 fstp dword ptr [esp]
004979F7 push 0x328
004979FC call 0x46eb30
00497A01 cmp word ptr [esi + 0x13e], 1
00497A09 jne 0x4a3dcc
00497A0F cmp dword ptr [esi + 0x144], 0x14
00497A16 jle 0x4a3dcc
00497A1C mov edx, dword ptr [esi]
00497A1E mov eax, dword ptr [edx + 0x14]
00497A21 mov ecx, esi
00497A23 call eax
00497A25 pop edi
00497A26 pop esi
00497A27 pop ebp
00497A28 pop ebx
00497A29 mov esp, ebp
00497A2B pop ebp
00497A2C ret 
; ACTION 531 RANGE 0049ED1A 0049EE20
0049ED1A mov ecx, esi
0049ED1C fstp st(0)
0049ED1E call 0x487ca0
0049ED23 mov edi, 1
0049ED28 mov byte ptr [esi + 0x18c], 9
0049ED2F cmp word ptr [esi + 0x13e], di
0049ED36 jne 0x49ed45
0049ED38 cmp dword ptr [esi + 0x144], 0x12
0049ED3F jge 0x49d671
0049ED45 mov ecx, esi
0049ED47 call 0x438c60
0049ED4C test al, al
0049ED4E je 0x49ed5b
0049ED50 mov eax, dword ptr [esi]
0049ED52 mov edx, dword ptr [eax + 8]
0049ED55 push 2
0049ED57 mov ecx, esi
0049ED59 call edx
0049ED5B cmp dword ptr [esi + 0x144], 0
0049ED62 jne 0x4a3dcc
0049ED68 cmp word ptr [esi + 0x142], 0
0049ED70 jne 0x4a3dcc
0049ED76 cmp word ptr [esi + 0x140], 0
0049ED7E jne 0x4a3dcc
0049ED84 cmp word ptr [esi + 0x13e], di
0049ED8B jne 0x4a3dcc
0049ED91 push 0x78
0049ED93 push 0xc8
0049ED98 mov ecx, esi
0049ED9A call 0x47a9e0
0049ED9F push 0x32
0049EDA1 mov ecx, esi
0049EDA3 call 0x487870
0049EDA8 fldz 
0049EDAA mov dword ptr [esi + 0x190], edi
0049EDB0 fstp dword ptr [esp + 0x5b8]
0049EDB7 fld dword ptr [0x85ae94]
0049EDBD push 3
0049EDBF fstp dword ptr [esp + 0x5c0]
0049EDC6 lea ecx, [esp + 0x5bc]
0049EDCD fld dword ptr [0x85bc44]
0049EDD3 push ecx
0049EDD4 fstp dword ptr [esp + 0x5c8]
0049EDDB push ebp
0049EDDC movzx eax, byte ptr [esi + 0x104]
0049EDE3 fld dword ptr [esi + 0xf0]
0049EDE9 fsub qword ptr [0x871520]
0049EDEF movsx edx, al
0049EDF2 push eax
0049EDF3 sub esp, 8
0049EDF6 imul edx, edx, 0x32
0049EDF9 fstp dword ptr [esp + 0x30]
0049EDFD fld dword ptr [esp + 0x30]
0049EE01 fstp dword ptr [esp + 4]
0049EE05 mov dword ptr [esp + 0x30], edx
0049EE09 fild dword ptr [esp + 0x30]
0049EE0D fadd dword ptr [esi + 0xec]
0049EE13 fstp dword ptr [esp + 0x30]
0049EE17 fld dword ptr [esp + 0x30]
0049EE1B jmp 0x49ecfa
; ACTION 512 RANGE 0049C4DF 0049CB67
0049C4DF mov edi, 5
0049C4E4 fstp st(0)
0049C4E6 cmp word ptr [esi + 0x13e], di
0049C4ED jne 0x49c4fb
0049C4EF mov ecx, esi
0049C4F1 call 0x487ca0
0049C4F6 mov edx, 1
0049C4FB mov byte ptr [esi + 0x18c], 8
0049C502 cmp word ptr [esi + 0x13e], dx
0049C509 jg 0x49c51b
0049C50B cmp dword ptr [esi + 0x760], 0
0049C512 jne 0x49c51b
0049C514 mov byte ptr [esi + 0x7f4], 0
0049C51B movzx eax, word ptr [esi + 0x13e]
0049C522 cmp ax, di
0049C525 jge 0x49c55a
0049C527 cmp ax, 4
0049C52B jne 0x49c54b
0049C52D fld dword ptr [0x85bc6c]
0049C533 fstp dword ptr [esi + 0x100]
0049C539 fld dword ptr [esi + 0xf8]
0049C53F fsub qword ptr [0x85b848]
0049C545 fstp dword ptr [esi + 0xf8]
0049C54B mov ecx, esi
0049C54D call 0x487ea0
0049C552 test al, al
0049C554 jne 0x49a820
0049C55A mov ebp, 2
0049C55F cmp word ptr [esi + 0x13e], bp
0049C566 lea ebx, [ebp - 1]
0049C569 jne 0x49ca28
0049C56F cmp word ptr [esi + 0x142], 0
0049C577 jne 0x49ca28
0049C57D cmp word ptr [esi + 0x140], bx
0049C584 jne 0x49ca28
0049C58A push 0x78
0049C58C push 0xc8
0049C591 mov ecx, esi
0049C593 call 0x47a9e0
0049C598 push 0x32
0049C59A mov ecx, esi
0049C59C mov dword ptr [esi + 0x190], ebx
0049C5A2 call 0x487870
0049C5A7 push 4
0049C5A9 mov ecx, esi
0049C5AB call 0x464980
0049C5B0 cmp word ptr [esi + 0x7d6], 0
0049C5B8 jne 0x49c6b6
0049C5BE fld dword ptr [0x85ae94]
0049C5C4 push 3
0049C5C6 fstp dword ptr [esp + 0x274]
0049C5CD lea ecx, [esp + 0x274]
0049C5D4 fld dword ptr [0x85b3b0]
0049C5DA push ecx
0049C5DB fstp dword ptr [esp + 0x27c]
0049C5E2 push ebx
0049C5E3 fldz 
0049C5E5 mov ecx, esi
0049C5E7 fstp dword ptr [esp + 0x284]
0049C5EE movzx eax, byte ptr [esi + 0x104]
0049C5F5 fld dword ptr [esi + 0xf0]
0049C5FB fadd qword ptr [0x85bbc8]
0049C601 movsx edx, al
0049C604 imul edx, edx, 0x32
0049C607 fstp dword ptr [esp + 0x24]
0049C60B fld dword ptr [esp + 0x24]
0049C60F push eax
0049C610 sub esp, 8
0049C613 mov dword ptr [esp + 0x30], edx
0049C617 fstp dword ptr [esp + 4]
0049C61B fild dword ptr [esp + 0x30]
0049C61F fadd dword ptr [esi + 0xec]
0049C625 fstp dword ptr [esp + 0x30]
0049C629 fld dword ptr [esp + 0x30]
0049C62D fstp dword ptr [esp]
0049C630 push 0x32c
0049C635 call 0x46eb30
0049C63A fld dword ptr [0x85b9e0]
0049C640 fstp dword ptr [esp + 0x270]
0049C647 push 3
0049C649 fld dword ptr [0x85b3b0]
0049C64F lea ecx, [esp + 0x274]
0049C656 fstp dword ptr [esp + 0x278]
0049C65D push ecx
0049C65E fldz 
0049C660 push ebx
0049C661 fstp dword ptr [esp + 0x284]
0049C668 mov ecx, esi
0049C66A movzx eax, byte ptr [esi + 0x104]
0049C671 fld dword ptr [esi + 0xf0]
0049C677 fadd qword ptr [0x85bbc8]
0049C67D movsx edx, al
0049C680 imul edx, edx, 0x32
0049C683 fstp dword ptr [esp + 0x24]
0049C687 fld dword ptr [esp + 0x24]
0049C68B push eax
0049C68C sub esp, 8
0049C68F mov dword ptr [esp + 0x30], edx
0049C693 fstp dword ptr [esp + 4]
0049C697 fild dword ptr [esp + 0x30]
0049C69B fadd dword ptr [esi + 0xec]
0049C6A1 fstp dword ptr [esp + 0x30]
0049C6A5 fld dword ptr [esp + 0x30]
0049C6A9 fstp dword ptr [esp]
0049C6AC push 0x32c
0049C6B1 call 0x46eb30
0049C6B6 cmp word ptr [esi + 0x7d6], bx
0049C6BD jne 0x49c831
0049C6C3 fld dword ptr [0x85bbe4]
0049C6C9 push 3
0049C6CB fstp dword ptr [esp + 0x134]
0049C6D2 lea ecx, [esp + 0x134]
0049C6D9 fld dword ptr [0x85b3b0]
0049C6DF push ecx
0049C6E0 fstp dword ptr [esp + 0x13c]
0049C6E7 push ebx
0049C6E8 fldz 
0049C6EA mov ecx, esi
0049C6EC fstp dword ptr [esp + 0x144]
0049C6F3 movzx eax, byte ptr [esi + 0x104]
0049C6FA fld dword ptr [esi + 0xf0]
0049C700 fadd qword ptr [0x85bbc8]
0049C706 movsx edx, al
0049C709 imul edx, edx, 0x32
0049C70C fstp dword ptr [esp + 0x24]
0049C710 fld dword ptr [esp + 0x24]
0049C714 push eax
0049C715 sub esp, 8
0049C718 mov dword ptr [esp + 0x30], edx
0049C71C fstp dword ptr [esp + 4]
0049C720 fild dword ptr [esp + 0x30]
0049C724 fadd dword ptr [esi + 0xec]
0049C72A fstp dword ptr [esp + 0x30]
0049C72E fld dword ptr [esp + 0x30]
0049C732 fstp dword ptr [esp]
0049C735 push 0x32c
0049C73A call 0x46eb30
0049C73F fldz 
0049C741 fst dword ptr [esp + 0x130]
0049C748 push 3
0049C74A fld dword ptr [0x85b3b0]
0049C750 lea ecx, [esp + 0x134]
0049C757 fstp dword ptr [esp + 0x138]
0049C75E push ecx
0049C75F push ebx
0049C760 mov ecx, esi
0049C762 fstp dword ptr [esp + 0x144]
0049C769 movzx eax, byte ptr [esi + 0x104]
0049C770 fld dword ptr [esi + 0xf0]
0049C776 movsx edx, al
0049C779 fadd qword ptr [0x85bbc8]
0049C77F imul edx, edx, 0x32
0049C782 fstp dword ptr [esp + 0x24]
0049C786 fld dword ptr [esp + 0x24]
0049C78A push eax
0049C78B sub esp, 8
0049C78E mov dword ptr [esp + 0x30], edx
0049C792 fstp dword ptr [esp + 4]
0049C796 fild dword ptr [esp + 0x30]
0049C79A fadd dword ptr [esi + 0xec]
0049C7A0 fstp dword ptr [esp + 0x30]
0049C7A4 fld dword ptr [esp + 0x30]
0049C7A8 fstp dword ptr [esp]
0049C7AB push 0x32c
0049C7B0 call 0x46eb30
0049C7B5 fld dword ptr [0x85bb84]
0049C7BB fstp dword ptr [esp + 0x130]
0049C7C2 push 3
0049C7C4 fld dword ptr [0x85b3b0]
0049C7CA lea ecx, [esp + 0x134]
0049C7D1 fstp dword ptr [esp + 0x138]
0049C7D8 push ecx
0049C7D9 fldz 
0049C7DB push ebx
0049C7DC fstp dword ptr [esp + 0x144]
0049C7E3 movzx eax, byte ptr [esi + 0x104]
0049C7EA fld dword ptr [esi + 0xf0]
0049C7F0 fadd qword ptr [0x85bbc8]
0049C7F6 movsx edx, al
0049C7F9 push eax
0049C7FA sub esp, 8
0049C7FD imul edx, edx, 0x32
0049C800 fstp dword ptr [esp + 0x30]
0049C804 fld dword ptr [esp + 0x30]
0049C808 fstp dword ptr [esp + 4]
0049C80C mov dword ptr [esp + 0x30], edx
0049C810 fild dword ptr [esp + 0x30]
0049C814 fadd dword ptr [esi + 0xec]
0049C81A fstp dword ptr [esp + 0x30]
0049C81E fld dword ptr [esp + 0x30]
0049C822 mov ecx, esi
0049C824 fstp dword ptr [esp]
0049C827 push 0x32c
0049C82C call 0x46eb30
0049C831 cmp word ptr [esi + 0x7d6], bp
0049C838 jne 0x49ca28
0049C83E fld dword ptr [0x85b98c]
0049C844 push 3
0049C846 fstp dword ptr [esp + 0xec]
0049C84D lea ecx, [esp + 0xec]
0049C854 fld dword ptr [0x85b3b0]
0049C85A push ecx
0049C85B fstp dword ptr [esp + 0xf4]
0049C862 push ebx
0049C863 fldz 
0049C865 mov ecx, esi
0049C867 fstp dword ptr [esp + 0xfc]
0049C86E movzx eax, byte ptr [esi + 0x104]
0049C875 fld dword ptr [esi + 0xf0]
0049C87B fadd qword ptr [0x85bbc8]
0049C881 movsx edx, al
0049C884 imul edx, edx, 0x32
0049C887 fstp dword ptr [esp + 0x24]
0049C88B fld dword ptr [esp + 0x24]
0049C88F push eax
0049C890 sub esp, 8
0049C893 mov dword ptr [esp + 0x30], edx
0049C897 fstp dword ptr [esp + 4]
0049C89B fild dword ptr [esp + 0x30]
0049C89F fadd dword ptr [esi + 0xec]
0049C8A5 fstp dword ptr [esp + 0x30]
0049C8A9 fld dword ptr [esp + 0x30]
0049C8AD fstp dword ptr [esp]
0049C8B0 push 0x32c
0049C8B5 call 0x46eb30
0049C8BA fld dword ptr [0x85b3b0]
0049C8C0 fst dword ptr [esp + 0xe8]
0049C8C7 push 3
0049C8C9 fstp dword ptr [esp + 0xf0]
0049C8D0 lea ecx, [esp + 0xec]
0049C8D7 fldz 
0049C8D9 push ecx
0049C8DA fstp dword ptr [esp + 0xf8]
0049C8E1 push ebx
0049C8E2 movzx eax, byte ptr [esi + 0x104]
0049C8E9 fld dword ptr [esi + 0xf0]
0049C8EF fadd qword ptr [0x85bbc8]
0049C8F5 movsx edx, al
0049C8F8 imul edx, edx, 0x32
0049C8FB fstp dword ptr [esp + 0x24]
0049C8FF fld dword ptr [esp + 0x24]
0049C903 push eax
0049C904 sub esp, 8
0049C907 mov dword ptr [esp + 0x30], edx
0049C90B mov ecx, esi
0049C90D fstp dword ptr [esp + 4]
0049C911 fild dword ptr [esp + 0x30]
0049C915 fadd dword ptr [esi + 0xec]
0049C91B fstp dword ptr [esp + 0x30]
0049C91F fld dword ptr [esp + 0x30]
0049C923 fstp dword ptr [esp]
0049C926 push 0x32c
0049C92B call 0x46eb30
0049C930 fld dword ptr [0x85b9e8]
0049C936 fstp dword ptr [esp + 0xe8]
0049C93D push 3
0049C93F fld dword ptr [0x85b3b0]
0049C945 lea ecx, [esp + 0xec]
0049C94C fstp dword ptr [esp + 0xf0]
0049C953 push ecx
0049C954 fldz 
0049C956 push ebx
0049C957 fstp dword ptr [esp + 0xfc]
0049C95E movzx eax, byte ptr [esi + 0x104]
0049C965 fld dword ptr [esi + 0xf0]
0049C96B fadd qword ptr [0x85bbc8]
0049C971 movsx edx, al
0049C974 push eax
0049C975 sub esp, 8
0049C978 imul edx, edx, 0x32
0049C97B fstp dword ptr [esp + 0x30]
0049C97F fld dword ptr [esp + 0x30]
0049C983 fstp dword ptr [esp + 4]
0049C987 mov dword ptr [esp + 0x30], edx
0049C98B fild dword ptr [esp + 0x30]
0049C98F fadd dword ptr [esi + 0xec]
0049C995 fstp dword ptr [esp + 0x30]
0049C999 fld dword ptr [esp + 0x30]
0049C99D mov ecx, esi
0049C99F fstp dword ptr [esp]
0049C9A2 push 0x32c
0049C9A7 call 0x46eb30
0049C9AC fld dword ptr [0x85b998]
0049C9B2 fstp dword ptr [esp + 0xe8]
0049C9B9 push 3
0049C9BB fld dword ptr [0x85b3b0]
0049C9C1 lea ecx, [esp + 0xec]
0049C9C8 fstp dword ptr [esp + 0xf0]
0049C9CF push ecx
0049C9D0 fldz 
0049C9D2 push ebx
0049C9D3 fstp dword ptr [esp + 0xfc]
0049C9DA mov ecx, esi
0049C9DC movzx eax, byte ptr [esi + 0x104]
0049C9E3 fld dword ptr [esi + 0xf0]
0049C9E9 fadd qword ptr [0x85bbc8]
0049C9EF movsx edx, al
0049C9F2 imul edx, edx, 0x32
0049C9F5 fstp dword ptr [esp + 0x24]
0049C9F9 fld dword ptr [esp + 0x24]
0049C9FD push eax
0049C9FE sub esp, 8
0049CA01 mov dword ptr [esp + 0x30], edx
0049CA05 fstp dword ptr [esp + 4]
0049CA09 fild dword ptr [esp + 0x30]
0049CA0D fadd dword ptr [esi + 0xec]
0049CA13 fstp dword ptr [esp + 0x30]
0049CA17 fld dword ptr [esp + 0x30]
0049CA1B fstp dword ptr [esp]
0049CA1E push 0x32c
0049CA23 call 0x46eb30
0049CA28 mov ecx, esi
0049CA2A call 0x438c60
0049CA2F test al, al
0049CA31 je 0x49ca3e
0049CA33 mov eax, dword ptr [esi]
0049CA35 mov edx, dword ptr [eax + 8]
0049CA38 push 0
0049CA3A mov ecx, esi
0049CA3C call edx
0049CA3E mov eax, dword ptr [esi + 0x144]
0049CA44 test eax, eax
0049CA46 jne 0x49ca67
0049CA48 cmp word ptr [esi + 0x142], ax
0049CA4F jne 0x49ca67
0049CA51 cmp word ptr [esi + 0x140], ax
0049CA58 jne 0x49ca67
0049CA5A cmp word ptr [esi + 0x13e], di
0049CA61 je 0x497f4f
0049CA67 cmp word ptr [esi + 0x13e], bx
0049CA6E jne 0x49cb4b
0049CA74 cmp eax, 0x14
0049CA77 jle 0x49cad6
0049CA79 cmp word ptr [esi + 0x7d6], 0
0049CA81 jne 0x49cad6
0049CA83 mov word ptr [esi + 0x7d6], bx
0049CA8A fld dword ptr [esi + 0xf0]
0049CA90 movzx eax, byte ptr [esi + 0x104]
0049CA97 fadd qword ptr [0x85bbf0]
0049CA9D push ebx
0049CA9E push eax
0049CA9F movsx eax, al
0049CAA2 fstp dword ptr [esp + 0x20]
0049CAA6 fld dword ptr [esp + 0x20]
0049CAAA imul eax, eax, 0x23
0049CAAD sub esp, 8
0049CAB0 mov dword ptr [esp + 0x28], eax
0049CAB4 mov ecx, esi
0049CAB6 fstp dword ptr [esp + 4]
0049CABA fld dword ptr [esi + 0xec]
0049CAC0 fisub dword ptr [esp + 0x28]
0049CAC4 fstp dword ptr [esp + 0x28]
0049CAC8 fld dword ptr [esp + 0x28]
0049CACC fstp dword ptr [esp]
0049CACF push 0x3e
0049CAD1 call 0x438ce0
0049CAD6 cmp dword ptr [esi + 0x144], 0x3c
0049CADD jle 0x49cb39
0049CADF mov word ptr [esi + 0x7d6], bp
0049CAE6 fld dword ptr [esi + 0xf0]
0049CAEC movzx eax, byte ptr [esi + 0x104]
0049CAF3 fadd qword ptr [0x85bbf0]
0049CAF9 movsx ecx, al
0049CAFC fstp dword ptr [esp + 0x18]
0049CB00 fld dword ptr [esp + 0x18]
0049CB04 imul ecx, ecx, 0x23
0049CB07 push ebx
0049CB08 push eax
0049CB09 sub esp, 8
0049CB0C mov dword ptr [esp + 0x28], ecx
0049CB10 mov ecx, esi
0049CB12 fstp dword ptr [esp + 4]
0049CB16 fld dword ptr [esi + 0xec]
0049CB1C fisub dword ptr [esp + 0x28]
0049CB20 fstp dword ptr [esp + 0x28]
0049CB24 fld dword ptr [esp + 0x28]
0049CB28 fstp dword ptr [esp]
0049CB2B push 0x3e
0049CB2D call 0x438ce0
0049CB32 mov byte ptr [esi + 0x7f4], 0
0049CB39 cmp byte ptr [esi + 0x7f4], 0
0049CB40 jne 0x49cb4b
0049CB42 mov edx, dword ptr [esi]
0049CB44 mov eax, dword ptr [edx + 0x14]
0049CB47 mov ecx, esi
0049CB49 call eax
0049CB4B cmp word ptr [esi + 0x13e], 3
0049CB53 jne 0x4a3dcc
0049CB59 movsx eax, word ptr [esi + 0x7d6]
0049CB60 add eax, ebx
0049CB62 jmp 0x498d6a
; ACTION 513 RANGE 0049CB67 0049D312
0049CB67 mov edi, 5
0049CB6C fstp st(0)
0049CB6E cmp word ptr [esi + 0x13e], di
0049CB75 jne 0x49cb83
0049CB77 mov ecx, esi
0049CB79 call 0x487ca0
0049CB7E mov edx, 1
0049CB83 mov byte ptr [esi + 0x18c], 8
0049CB8A cmp word ptr [esi + 0x13e], dx
0049CB91 jg 0x49cba3
0049CB93 cmp dword ptr [esi + 0x764], 0
0049CB9A jne 0x49cba3
0049CB9C mov byte ptr [esi + 0x7f4], 0
0049CBA3 movzx eax, word ptr [esi + 0x13e]
0049CBAA cmp ax, di
0049CBAD jge 0x49cbe2
0049CBAF cmp ax, 4
0049CBB3 jne 0x49cbd3
0049CBB5 fld dword ptr [0x85bc6c]
0049CBBB fstp dword ptr [esi + 0x100]
0049CBC1 fld dword ptr [esi + 0xf8]
0049CBC7 fsub qword ptr [0x85b848]
0049CBCD fstp dword ptr [esi + 0xf8]
0049CBD3 mov ecx, esi
0049CBD5 call 0x487ea0
0049CBDA test al, al
0049CBDC jne 0x49a820
0049CBE2 mov ebp, 2
0049CBE7 cmp word ptr [esi + 0x13e], bp
0049CBEE lea ebx, [ebp - 1]
0049CBF1 jne 0x49d1e2
0049CBF7 cmp word ptr [esi + 0x142], 0
0049CBFF jne 0x49d1e2
0049CC05 cmp word ptr [esi + 0x140], bx
0049CC0C jne 0x49d1e2
0049CC12 push 0x78
0049CC14 push 0xc8
0049CC19 mov ecx, esi
0049CC1B call 0x47a9e0
0049CC20 push 0x32
0049CC22 mov ecx, esi
0049CC24 mov dword ptr [esi + 0x190], ebx
0049CC2A call 0x487870
0049CC2F push 4
0049CC31 mov ecx, esi
0049CC33 call 0x464980
0049CC38 cmp word ptr [esi + 0x7d6], 0
0049CC40 jne 0x49cdb4
0049CC46 fld dword ptr [0x85bbe4]
0049CC4C push 3
0049CC4E fstp dword ptr [esp + 0x14c]
0049CC55 lea ecx, [esp + 0x14c]
0049CC5C fld dword ptr [0x85b3b0]
0049CC62 push ecx
0049CC63 fstp dword ptr [esp + 0x154]
0049CC6A push ebx
0049CC6B fldz 
0049CC6D mov ecx, esi
0049CC6F fstp dword ptr [esp + 0x15c]
0049CC76 movzx eax, byte ptr [esi + 0x104]
0049CC7D fld dword ptr [esi + 0xf0]
0049CC83 fadd qword ptr [0x85bbc8]
0049CC89 movsx edx, al
0049CC8C imul edx, edx, 0x32
0049CC8F fstp dword ptr [esp + 0x24]
0049CC93 fld dword ptr [esp + 0x24]
0049CC97 push eax
0049CC98 sub esp, 8
0049CC9B mov dword ptr [esp + 0x30], edx
0049CC9F fstp dword ptr [esp + 4]
0049CCA3 fild dword ptr [esp + 0x30]
0049CCA7 fadd dword ptr [esi + 0xec]
0049CCAD fstp dword ptr [esp + 0x30]
0049CCB1 fld dword ptr [esp + 0x30]
0049CCB5 fstp dword ptr [esp]
0049CCB8 push 0x32c
0049CCBD call 0x46eb30
0049CCC2 fldz 
0049CCC4 fst dword ptr [esp + 0x148]
0049CCCB push 3
0049CCCD fld dword ptr [0x85b3b0]
0049CCD3 lea ecx, [esp + 0x14c]
0049CCDA fstp dword ptr [esp + 0x150]
0049CCE1 push ecx
0049CCE2 push ebx
0049CCE3 mov ecx, esi
0049CCE5 fstp dword ptr [esp + 0x15c]
0049CCEC movzx eax, byte ptr [esi + 0x104]
0049CCF3 fld dword ptr [esi + 0xf0]
0049CCF9 movsx edx, al
0049CCFC fadd qword ptr [0x85bbc8]
0049CD02 imul edx, edx, 0x32
0049CD05 fstp dword ptr [esp + 0x24]
0049CD09 fld dword ptr [esp + 0x24]
0049CD0D push eax
0049CD0E sub esp, 8
0049CD11 mov dword ptr [esp + 0x30], edx
0049CD15 fstp dword ptr [esp + 4]
0049CD19 fild dword ptr [esp + 0x30]
0049CD1D fadd dword ptr [esi + 0xec]
0049CD23 fstp dword ptr [esp + 0x30]
0049CD27 fld dword ptr [esp + 0x30]
0049CD2B fstp dword ptr [esp]
0049CD2E push 0x32c
0049CD33 call 0x46eb30
0049CD38 fld dword ptr [0x85bb84]
0049CD3E fstp dword ptr [esp + 0x148]
0049CD45 push 3
0049CD47 fld dword ptr [0x85b3b0]
0049CD4D lea ecx, [esp + 0x14c]
0049CD54 fstp dword ptr [esp + 0x150]
0049CD5B push ecx
0049CD5C fldz 
0049CD5E push ebx
0049CD5F fstp dword ptr [esp + 0x15c]
0049CD66 movzx eax, byte ptr [esi + 0x104]
0049CD6D fld dword ptr [esi + 0xf0]
0049CD73 fadd qword ptr [0x85bbc8]
0049CD79 movsx edx, al
0049CD7C push eax
0049CD7D sub esp, 8
0049CD80 imul edx, edx, 0x32
0049CD83 fstp dword ptr [esp + 0x30]
0049CD87 fld dword ptr [esp + 0x30]
0049CD8B fstp dword ptr [esp + 4]
0049CD8F mov dword ptr [esp + 0x30], edx
0049CD93 fild dword ptr [esp + 0x30]
0049CD97 fadd dword ptr [esi + 0xec]
0049CD9D fstp dword ptr [esp + 0x30]
0049CDA1 fld dword ptr [esp + 0x30]
0049CDA5 mov ecx, esi
0049CDA7 fstp dword ptr [esp]
0049CDAA push 0x32c
0049CDAF call 0x46eb30
0049CDB4 cmp word ptr [esi + 0x7d6], bx
0049CDBB jne 0x49cfab
0049CDC1 fld dword ptr [0x85b98c]
0049CDC7 push 3
0049CDC9 fstp dword ptr [esp + 0x104]
0049CDD0 lea ecx, [esp + 0x104]
0049CDD7 fld dword ptr [0x85b3b0]
0049CDDD push ecx
0049CDDE fstp dword ptr [esp + 0x10c]
0049CDE5 push ebx
0049CDE6 fldz 
0049CDE8 mov ecx, esi
0049CDEA fstp dword ptr [esp + 0x114]
0049CDF1 movzx eax, byte ptr [esi + 0x104]
0049CDF8 fld dword ptr [esi + 0xf0]
0049CDFE fadd qword ptr [0x85bbc8]
0049CE04 movsx edx, al
0049CE07 imul edx, edx, 0x32
0049CE0A fstp dword ptr [esp + 0x24]
0049CE0E fld dword ptr [esp + 0x24]
0049CE12 push eax
0049CE13 sub esp, 8
0049CE16 mov dword ptr [esp + 0x30], edx
0049CE1A fstp dword ptr [esp + 4]
0049CE1E fild dword ptr [esp + 0x30]
0049CE22 fadd dword ptr [esi + 0xec]
0049CE28 fstp dword ptr [esp + 0x30]
0049CE2C fld dword ptr [esp + 0x30]
0049CE30 fstp dword ptr [esp]
0049CE33 push 0x32c
0049CE38 call 0x46eb30
0049CE3D fld dword ptr [0x85b3b0]
0049CE43 fst dword ptr [esp + 0x100]
0049CE4A push 3
0049CE4C fstp dword ptr [esp + 0x108]
0049CE53 lea ecx, [esp + 0x104]
0049CE5A fldz 
0049CE5C push ecx
0049CE5D fstp dword ptr [esp + 0x110]
0049CE64 push ebx
0049CE65 movzx eax, byte ptr [esi + 0x104]
0049CE6C fld dword ptr [esi + 0xf0]
0049CE72 fadd qword ptr [0x85bbc8]
0049CE78 movsx edx, al
0049CE7B imul edx, edx, 0x32
0049CE7E fstp dword ptr [esp + 0x24]
0049CE82 fld dword ptr [esp + 0x24]
0049CE86 push eax
0049CE87 sub esp, 8
0049CE8A mov dword ptr [esp + 0x30], edx
0049CE8E mov ecx, esi
0049CE90 fstp dword ptr [esp + 4]
0049CE94 fild dword ptr [esp + 0x30]
0049CE98 fadd dword ptr [esi + 0xec]
0049CE9E fstp dword ptr [esp + 0x30]
0049CEA2 fld dword ptr [esp + 0x30]
0049CEA6 fstp dword ptr [esp]
0049CEA9 push 0x32c
0049CEAE call 0x46eb30
0049CEB3 fld dword ptr [0x85b9e8]
0049CEB9 fstp dword ptr [esp + 0x100]
0049CEC0 push 3
0049CEC2 fld dword ptr [0x85b3b0]
0049CEC8 lea ecx, [esp + 0x104]
0049CECF fstp dword ptr [esp + 0x108]
0049CED6 push ecx
0049CED7 fldz 
0049CED9 push ebx
0049CEDA fstp dword ptr [esp + 0x114]
0049CEE1 movzx eax, byte ptr [esi + 0x104]
0049CEE8 fld dword ptr [esi + 0xf0]
0049CEEE fadd qword ptr [0x85bbc8]
0049CEF4 movsx edx, al
0049CEF7 push eax
0049CEF8 sub esp, 8
0049CEFB imul edx, edx, 0x32
0049CEFE fstp dword ptr [esp + 0x30]
0049CF02 fld dword ptr [esp + 0x30]
0049CF06 fstp dword ptr [esp + 4]
0049CF0A mov dword ptr [esp + 0x30], edx
0049CF0E fild dword ptr [esp + 0x30]
0049CF12 fadd dword ptr [esi + 0xec]
0049CF18 fstp dword ptr [esp + 0x30]
0049CF1C fld dword ptr [esp + 0x30]
0049CF20 mov ecx, esi
0049CF22 fstp dword ptr [esp]
0049CF25 push 0x32c
0049CF2A call 0x46eb30
0049CF2F fld dword ptr [0x85b998]
0049CF35 fstp dword ptr [esp + 0x100]
0049CF3C push 3
0049CF3E fld dword ptr [0x85b3b0]
0049CF44 lea ecx, [esp + 0x104]
0049CF4B fstp dword ptr [esp + 0x108]
0049CF52 push ecx
0049CF53 fldz 
0049CF55 push ebx
0049CF56 fstp dword ptr [esp + 0x114]
0049CF5D mov ecx, esi
0049CF5F movzx eax, byte ptr [esi + 0x104]
0049CF66 fld dword ptr [esi + 0xf0]
0049CF6C fadd qword ptr [0x85bbc8]
0049CF72 movsx edx, al
0049CF75 imul edx, edx, 0x32
0049CF78 fstp dword ptr [esp + 0x24]
0049CF7C fld dword ptr [esp + 0x24]
0049CF80 push eax
0049CF81 sub esp, 8
0049CF84 mov dword ptr [esp + 0x30], edx
0049CF88 fstp dword ptr [esp + 4]
0049CF8C fild dword ptr [esp + 0x30]
0049CF90 fadd dword ptr [esi + 0xec]
0049CF96 fstp dword ptr [esp + 0x30]
0049CF9A fld dword ptr [esp + 0x30]
0049CF9E fstp dword ptr [esp]
0049CFA1 push 0x32c
0049CFA6 call 0x46eb30
0049CFAB cmp word ptr [esi + 0x7d6], bp
0049CFB2 jne 0x49d1e2
0049CFB8 fld dword ptr [0x871540]
0049CFBE push 3
0049CFC0 fstp dword ptr [esp + 0x44]
0049CFC4 lea ecx, [esp + 0x44]
0049CFC8 fld dword ptr [0x85b3b0]
0049CFCE push ecx
0049CFCF fstp dword ptr [esp + 0x4c]
0049CFD3 push ebx
0049CFD4 fldz 
0049CFD6 mov ecx, esi
0049CFD8 fstp dword ptr [esp + 0x54]
0049CFDC movzx eax, byte ptr [esi + 0x104]
0049CFE3 fld dword ptr [esi + 0xf0]
0049CFE9 fadd qword ptr [0x85bbc8]
0049CFEF movsx edx, al
0049CFF2 imul edx, edx, 0x32
0049CFF5 fstp dword ptr [esp + 0x24]
0049CFF9 fld dword ptr [esp + 0x24]
0049CFFD push eax
0049CFFE sub esp, 8
0049D001 mov dword ptr [esp + 0x30], edx
0049D005 fstp dword ptr [esp + 4]
0049D009 fild dword ptr [esp + 0x30]
0049D00D fadd dword ptr [esi + 0xec]
0049D013 fstp dword ptr [esp + 0x30]
0049D017 fld dword ptr [esp + 0x30]
0049D01B fstp dword ptr [esp]
0049D01E push 0x32c
0049D023 call 0x46eb30
0049D028 fld dword ptr [0x85bbe4]
0049D02E fstp dword ptr [esp + 0x40]
0049D032 push 3
0049D034 fld dword ptr [0x85b3b0]
0049D03A lea ecx, [esp + 0x44]
0049D03E fstp dword ptr [esp + 0x48]
0049D042 push ecx
0049D043 fldz 
0049D045 push ebx
0049D046 fstp dword ptr [esp + 0x54]
0049D04A mov ecx, esi
0049D04C movzx eax, byte ptr [esi + 0x104]
0049D053 fld dword ptr [esi + 0xf0]
0049D059 fadd qword ptr [0x85bbc8]
0049D05F movsx edx, al
0049D062 imul edx, edx, 0x32
0049D065 fstp dword ptr [esp + 0x24]
0049D069 fld dword ptr [esp + 0x24]
0049D06D push eax
0049D06E sub esp, 8
0049D071 mov dword ptr [esp + 0x30], edx
0049D075 fstp dword ptr [esp + 4]
0049D079 fild dword ptr [esp + 0x30]
0049D07D fadd dword ptr [esi + 0xec]
0049D083 fstp dword ptr [esp + 0x30]
0049D087 fld dword ptr [esp + 0x30]
0049D08B fstp dword ptr [esp]
0049D08E push 0x32c
0049D093 call 0x46eb30
0049D098 fldz 
0049D09A fst dword ptr [esp + 0x40]
0049D09E push 3
0049D0A0 fld dword ptr [0x85b3b0]
0049D0A6 lea ecx, [esp + 0x44]
0049D0AA fstp dword ptr [esp + 0x48]
0049D0AE push ecx
0049D0AF push ebx
0049D0B0 fstp dword ptr [esp + 0x54]
0049D0B4 movzx eax, byte ptr [esi + 0x104]
0049D0BB fld dword ptr [esi + 0xf0]
0049D0C1 movsx edx, al
0049D0C4 fadd qword ptr [0x85bbc8]
0049D0CA push eax
0049D0CB sub esp, 8
0049D0CE imul edx, edx, 0x32
0049D0D1 fstp dword ptr [esp + 0x30]
0049D0D5 fld dword ptr [esp + 0x30]
0049D0D9 fstp dword ptr [esp + 4]
0049D0DD mov dword ptr [esp + 0x30], edx
0049D0E1 fild dword ptr [esp + 0x30]
0049D0E5 fadd dword ptr [esi + 0xec]
0049D0EB fstp dword ptr [esp + 0x30]
0049D0EF fld dword ptr [esp + 0x30]
0049D0F3 mov ecx, esi
0049D0F5 fstp dword ptr [esp]
0049D0F8 push 0x32c
0049D0FD call 0x46eb30
0049D102 fld dword ptr [0x85bb84]
0049D108 fstp dword ptr [esp + 0x40]
0049D10C push 3
0049D10E fld dword ptr [0x85b3b0]
0049D114 lea ecx, [esp + 0x44]
0049D118 fstp dword ptr [esp + 0x48]
0049D11C push ecx
0049D11D fldz 
0049D11F push ebx
0049D120 fstp dword ptr [esp + 0x54]
0049D124 mov ecx, esi
0049D126 movzx eax, byte ptr [esi + 0x104]
0049D12D fld dword ptr [esi + 0xf0]
0049D133 fadd qword ptr [0x85bbc8]
0049D139 movsx edx, al
0049D13C imul edx, edx, 0x32
0049D13F fstp dword ptr [esp + 0x24]
0049D143 fld dword ptr [esp + 0x24]
0049D147 push eax
0049D148 sub esp, 8
0049D14B mov dword ptr [esp + 0x30], edx
0049D14F fstp dword ptr [esp + 4]
0049D153 fild dword ptr [esp + 0x30]
0049D157 fadd dword ptr [esi + 0xec]
0049D15D fstp dword ptr [esp + 0x30]
0049D161 fld dword ptr [esp + 0x30]
0049D165 fstp dword ptr [esp]
0049D168 push 0x32c
0049D16D call 0x46eb30
0049D172 fld dword ptr [0x85bb80]
0049D178 fstp dword ptr [esp + 0x40]
0049D17C push 3
0049D17E fld dword ptr [0x85b3b0]
0049D184 lea ecx, [esp + 0x44]
0049D188 fstp dword ptr [esp + 0x48]
0049D18C push ecx
0049D18D fldz 
0049D18F push ebx
0049D190 fstp dword ptr [esp + 0x54]
0049D194 mov ecx, esi
0049D196 movzx eax, byte ptr [esi + 0x104]
0049D19D fld dword ptr [esi + 0xf0]
0049D1A3 fadd qword ptr [0x85bbc8]
0049D1A9 movsx edx, al
0049D1AC imul edx, edx, 0x32
0049D1AF fstp dword ptr [esp + 0x24]
0049D1B3 fld dword ptr [esp + 0x24]
0049D1B7 push eax
0049D1B8 sub esp, 8
0049D1BB mov dword ptr [esp + 0x30], edx
0049D1BF fstp dword ptr [esp + 4]
0049D1C3 fild dword ptr [esp + 0x30]
0049D1C7 fadd dword ptr [esi + 0xec]
0049D1CD fstp dword ptr [esp + 0x30]
0049D1D1 fld dword ptr [esp + 0x30]
0049D1D5 fstp dword ptr [esp]
0049D1D8 push 0x32c
0049D1DD call 0x46eb30
0049D1E2 mov ecx, esi
0049D1E4 call 0x438c60
0049D1E9 test al, al
0049D1EB je 0x49d1f8
0049D1ED mov eax, dword ptr [esi]
0049D1EF mov edx, dword ptr [eax + 8]
0049D1F2 push 0
0049D1F4 mov ecx, esi
0049D1F6 call edx
0049D1F8 mov eax, dword ptr [esi + 0x144]
0049D1FE test eax, eax
0049D200 jne 0x49d221
0049D202 cmp word ptr [esi + 0x142], ax
0049D209 jne 0x49d221
0049D20B cmp word ptr [esi + 0x140], ax
0049D212 jne 0x49d221
0049D214 cmp word ptr [esi + 0x13e], di
0049D21B je 0x497f4f
0049D221 cmp word ptr [esi + 0x13e], bx
0049D228 jne 0x49cb4b
0049D22E cmp eax, 0x14
0049D231 jle 0x49d290
0049D233 cmp word ptr [esi + 0x7d6], 0
0049D23B jne 0x49d290
0049D23D mov word ptr [esi + 0x7d6], bx
0049D244 fld dword ptr [esi + 0xf0]
0049D24A movzx eax, byte ptr [esi + 0x104]
0049D251 fadd qword ptr [0x85bbf0]
0049D257 push ebx
0049D258 push eax
0049D259 movsx eax, al
0049D25C fstp dword ptr [esp + 0x20]
0049D260 fld dword ptr [esp + 0x20]
0049D264 imul eax, eax, 0x23
0049D267 sub esp, 8
0049D26A mov dword ptr [esp + 0x28], eax
0049D26E mov ecx, esi
0049D270 fstp dword ptr [esp + 4]
0049D274 fld dword ptr [esi + 0xec]
0049D27A fisub dword ptr [esp + 0x28]
0049D27E fstp dword ptr [esp + 0x28]
0049D282 fld dword ptr [esp + 0x28]
0049D286 fstp dword ptr [esp]
0049D289 push 0x3e
0049D28B call 0x438ce0
0049D290 cmp dword ptr [esi + 0x144], 0x3c
0049D297 jle 0x49d2f3
0049D299 mov word ptr [esi + 0x7d6], bp
0049D2A0 fld dword ptr [esi + 0xf0]
0049D2A6 movzx eax, byte ptr [esi + 0x104]
0049D2AD fadd qword ptr [0x85bbf0]
0049D2B3 movsx ecx, al
0049D2B6 fstp dword ptr [esp + 0x18]
0049D2BA fld dword ptr [esp + 0x18]
0049D2BE imul ecx, ecx, 0x23
0049D2C1 push ebx
0049D2C2 push eax
0049D2C3 sub esp, 8
0049D2C6 mov dword ptr [esp + 0x28], ecx
0049D2CA mov ecx, esi
0049D2CC fstp dword ptr [esp + 4]
0049D2D0 fld dword ptr [esi + 0xec]
0049D2D6 fisub dword ptr [esp + 0x28]
0049D2DA fstp dword ptr [esp + 0x28]
0049D2DE fld dword ptr [esp + 0x28]
0049D2E2 fstp dword ptr [esp]
0049D2E5 push 0x3e
0049D2E7 call 0x438ce0
0049D2EC mov byte ptr [esi + 0x7f4], 0
0049D2F3 cmp byte ptr [esi + 0x7f4], 0
0049D2FA jne 0x49cb4b
0049D300 cmp dword ptr [esi + 0x144], 8
0049D307 jl 0x49cb4b
0049D30D jmp 0x49cb42
; ACTION 414 RANGE 00497A2D 00497E76
00497A2D cmp word ptr [esi + 0x13e], 3
00497A35 fstp st(0)
00497A37 jne 0x497a40
00497A39 mov ecx, esi
00497A3B call 0x487ca0
00497A40 movzx eax, word ptr [esi + 0x13e]
00497A47 test ax, ax
00497A4A jne 0x497a56
00497A4C cmp word ptr [esi + 0x140], 8
00497A54 jge 0x497a66
00497A56 cmp ax, 2
00497A5A jne 0x497a9b
00497A5C cmp word ptr [esi + 0x140], 4
00497A64 jl 0x497a9b
00497A66 fld dword ptr [0x85bc6c]
00497A6C mov ecx, esi
00497A6E fstp dword ptr [esi + 0x100]
00497A74 fld dword ptr [esi + 0xf8]
00497A7A fsub qword ptr [0x85b848]
00497A80 fstp dword ptr [esi + 0xf8]
00497A86 call 0x487ea0
00497A8B test al, al
00497A8D je 0x497a9b
00497A8F mov ecx, esi
00497A91 call 0x4636b0
00497A96 jmp 0x49295d
00497A9B cmp dword ptr [esi + 0x764], 0
00497AA2 jne 0x497aab
00497AA4 mov byte ptr [esi + 0x7f4], 0
00497AAB mov ecx, esi
00497AAD call 0x438c60
00497AB2 test al, al
00497AB4 je 0x497ac1
00497AB6 mov edx, dword ptr [esi]
00497AB8 mov eax, dword ptr [edx + 8]
00497ABB push 0
00497ABD mov ecx, esi
00497ABF call eax
00497AC1 mov eax, dword ptr [esi + 0x144]
00497AC7 test eax, eax
00497AC9 jne 0x497afe
00497ACB cmp word ptr [esi + 0x142], ax
00497AD2 jne 0x497afe
00497AD4 cmp word ptr [esi + 0x140], ax
00497ADB jne 0x497afe
00497ADD mov ebp, 1
00497AE2 cmp word ptr [esi + 0x13e], bp
00497AE9 jne 0x497b03
00497AEB mov edx, dword ptr [esi]
00497AED mov eax, dword ptr [edx + 8]
00497AF0 push 9
00497AF2 mov ecx, esi
00497AF4 call eax
00497AF6 pop edi
00497AF7 pop esi
00497AF8 pop ebp
00497AF9 pop ebx
00497AFA mov esp, ebp
00497AFC pop ebp
00497AFD ret 
00497AFE mov ebp, 1
00497B03 test eax, eax
00497B05 jne 0x497b23
00497B07 cmp word ptr [esi + 0x142], ax
00497B0E jne 0x497b23
00497B10 cmp word ptr [esi + 0x140], ax
00497B17 jne 0x497b23
00497B19 cmp word ptr [esi + 0x13e], 3
00497B21 je 0x497aeb
00497B23 cmp word ptr [esi + 0x13e], 0
00497B2B mov edi, 0xfffffff6
00497B30 jne 0x497cf7
00497B36 movzx eax, word ptr [esi + 0x142]
00497B3D test ax, ax
00497B40 jne 0x497cf7
00497B46 cmp word ptr [esi + 0x140], 4
00497B4E jne 0x497ba3
00497B50 cmp byte ptr [esi + 0x7f4], al
00497B56 je 0x497ba3
00497B58 movzx eax, byte ptr [esi + 0x104]
00497B5F fld dword ptr [esi + 0xf0]
00497B65 fadd qword ptr [0x858ed8]
00497B6B push ebp
00497B6C push eax
00497B6D movsx eax, al
00497B70 fstp dword ptr [esp + 0x1c]
00497B74 fld dword ptr [esp + 0x1c]
00497B78 mov ecx, eax
00497B7A shl ecx, 4
00497B7D sub esp, 8
00497B80 add ecx, eax
00497B82 add ecx, ecx
00497B84 fstp dword ptr [esp + 4]
00497B88 mov dword ptr [esp + 0x24], ecx
00497B8C fld dword ptr [esi + 0xec]
00497B92 fisub dword ptr [esp + 0x24]
00497B96 fstp dword ptr [esp + 0x24]
00497B9A fld dword ptr [esp + 0x24]
00497B9E jmp 0x4975df
00497BA3 test ax, ax
00497BA6 jne 0x497cf7
00497BAC cmp word ptr [esi + 0x140], 5
00497BB4 jne 0x497cf7
00497BBA push 0x32
00497BBC mov ecx, esi
00497BBE call 0x487870
00497BC3 mov eax, dword ptr [esi + 0x170]
00497BC9 movsx ecx, byte ptr [esi + 0x104]
00497BD0 fld dword ptr [eax + 0xec]
00497BD6 fsub dword ptr [esi + 0xec]
00497BDC mov dword ptr [esp + 0x14], ecx
00497BE0 sub esp, 8
00497BE3 fild dword ptr [esp + 0x1c]
00497BE7 fmulp st(1)
00497BE9 fstp dword ptr [esp + 0x1c]
00497BED fld dword ptr [esp + 0x1c]
00497BF1 fstp dword ptr [esp + 4]
00497BF5 fld dword ptr [eax + 0xf0]
00497BFB fsub dword ptr [esi + 0xf0]
00497C01 fstp dword ptr [esp + 0x1c]
00497C05 fld dword ptr [esp + 0x1c]
00497C09 fstp dword ptr [esp]
00497C0C call 0x409760
00497C11 add esp, 8
00497C14 call 0x820230
00497C19 neg ax
00497C1C cmp ax, di
00497C1F mov word ptr [esi + 0x7d4], ax
00497C26 jge 0x497c2f
00497C28 mov word ptr [esi + 0x7d4], di
00497C2F mov ebx, 0xa
00497C34 cmp word ptr [esi + 0x7d4], bx
00497C3B jle 0x497c44
00497C3D mov word ptr [esi + 0x7d4], bx
00497C44 push 2
00497C46 mov ecx, esi
00497C48 call 0x464980
00497C4D push 0x3c
00497C4F push 0xc8
00497C54 mov ecx, esi
00497C56 call 0x47a9e0
00497C5B mov dword ptr [esi + 0x190], ebp
00497C61 movsx edx, word ptr [esi + 0x7d4]
00497C68 mov dword ptr [esp + 0x14], edx
00497C6C push 4
00497C6E lea ecx, [esp + 0x6ac]
00497C75 fild dword ptr [esp + 0x18]
00497C79 push ecx
00497C7A push ebp
00497C7B mov ecx, esi
00497C7D fstp dword ptr [esp + 0x6b4]
00497C84 fld dword ptr [0x86782c]
00497C8A fstp dword ptr [esp + 0x6b8]
00497C91 fld1 
00497C93 fstp dword ptr [esp + 0x6bc]
00497C9A fldz 
00497C9C fstp dword ptr [esp + 0x6c0]
00497CA3 fld dword ptr [esi + 0xf0]
00497CA9 movzx eax, byte ptr [esi + 0x104]
00497CB0 fadd qword ptr [0x85bbc8]
00497CB6 push eax
00497CB7 movsx eax, al
00497CBA fstp dword ptr [esp + 0x24]
00497CBE mov edx, eax
00497CC0 fld dword ptr [esp + 0x24]
00497CC4 shl edx, 5
00497CC7 sub edx, eax
00497CC9 sub esp, 8
00497CCC add edx, edx
00497CCE mov dword ptr [esp + 0x2c], edx
00497CD2 fstp dword ptr [esp + 4]
00497CD6 fild dword ptr [esp + 0x2c]
00497CDA fadd dword ptr [esi + 0xec]
00497CE0 fstp dword ptr [esp + 0x2c]
00497CE4 fld dword ptr [esp + 0x2c]
00497CE8 fstp dword ptr [esp]
00497CEB push 0x321
00497CF0 call 0x46eb30
00497CF5 jmp 0x497cfc
00497CF7 mov ebx, 0xa
00497CFC movzx eax, word ptr [esi + 0x13e]
00497D03 cmp ax, bp
00497D06 jne 0x497d15
00497D08 cmp dword ptr [esi + 0x144], 0x19
00497D0F jge 0x49d671
00497D15 cmp ax, 2
00497D19 jne 0x4a3dcc
00497D1F cmp word ptr [esi + 0x142], 0
00497D27 jne 0x4a3dcc
00497D2D cmp word ptr [esi + 0x140], bp
00497D34 jne 0x4a3dcc
00497D3A push 0x32
00497D3C mov ecx, esi
00497D3E call 0x487870
00497D43 mov eax, dword ptr [esi + 0x170]
00497D49 movsx ecx, byte ptr [esi + 0x104]
00497D50 fld dword ptr [eax + 0xec]
00497D56 fsub dword ptr [esi + 0xec]
00497D5C mov dword ptr [esp + 0x14], ecx
00497D60 sub esp, 8
00497D63 fild dword ptr [esp + 0x1c]
00497D67 fmulp st(1)
00497D69 fstp dword ptr [esp + 0x1c]
00497D6D fld dword ptr [esp + 0x1c]
00497D71 fstp dword ptr [esp + 4]
00497D75 fld dword ptr [eax + 0xf0]
00497D7B fsub dword ptr [esi + 0xf0]
00497D81 fstp dword ptr [esp + 0x1c]
00497D85 fld dword ptr [esp + 0x1c]
00497D89 fstp dword ptr [esp]
00497D8C call 0x409760
00497D91 add esp, 8
00497D94 call 0x820230
00497D99 neg ax
00497D9C cmp ax, di
00497D9F mov word ptr [esi + 0x7d4], ax
00497DA6 jge 0x497daf
00497DA8 mov word ptr [esi + 0x7d4], di
00497DAF cmp word ptr [esi + 0x7d4], bx
00497DB6 jle 0x497dbf
00497DB8 mov word ptr [esi + 0x7d4], bx
00497DBF push 2
00497DC1 mov ecx, esi
00497DC3 call 0x464980
00497DC8 push 0x3c
00497DCA push 0xc8
00497DCF mov ecx, esi
00497DD1 call 0x47a9e0
00497DD6 mov dword ptr [esi + 0x190], ebp
00497DDC movsx edx, word ptr [esi + 0x7d4]
00497DE3 mov dword ptr [esp + 0x14], edx
00497DE7 push 4
00497DE9 lea ecx, [esp + 0x68c]
00497DF0 fild dword ptr [esp + 0x18]
00497DF4 push ecx
00497DF5 push ebp
00497DF6 mov ecx, esi
00497DF8 fstp dword ptr [esp + 0x694]
00497DFF fld dword ptr [0x86782c]
00497E05 fstp dword ptr [esp + 0x698]
00497E0C fld1 
00497E0E fst dword ptr [esp + 0x69c]
00497E15 fstp dword ptr [esp + 0x6a0]
00497E1C movzx eax, byte ptr [esi + 0x104]
00497E23 fld dword ptr [esi + 0xf0]
00497E29 fadd qword ptr [0x85bbc8]
00497E2F push eax
00497E30 movsx eax, al
00497E33 fstp dword ptr [esp + 0x24]
00497E37 mov edx, eax
00497E39 fld dword ptr [esp + 0x24]
00497E3D shl edx, 5
00497E40 sub edx, eax
00497E42 sub esp, 8
00497E45 add edx, edx
00497E47 mov dword ptr [esp + 0x2c], edx
00497E4B fstp dword ptr [esp + 4]
00497E4F fild dword ptr [esp + 0x2c]
00497E53 fadd dword ptr [esi + 0xec]
00497E59 fstp dword ptr [esp + 0x2c]
00497E5D fld dword ptr [esp + 0x2c]
00497E61 fstp dword ptr [esp]
00497E64 push 0x321
00497E69 call 0x46eb30
00497E6E pop edi
00497E6F pop esi
00497E70 pop ebp
00497E71 pop ebx
00497E72 mov esp, ebp
00497E74 pop ebp
00497E75 ret 
; ACTION 306 RANGE 0049553A 00495628
0049553A fstp st(0)
0049553C mov ecx, esi
0049553E fld dword ptr [esi + 0xf8]
00495544 fsub dword ptr [esi + 0x100]
0049554A fstp dword ptr [esi + 0xf8]
00495550 call 0x487ea0
00495555 test al, al
00495557 mov ecx, esi
00495559 jne 0x492ed9
0049555F call 0x438c60
00495564 test al, al
00495566 je 0x495573
00495568 mov edx, dword ptr [esi]
0049556A mov eax, dword ptr [edx + 8]
0049556D push 9
0049556F mov ecx, esi
00495571 call eax
00495573 cmp word ptr [esi + 0x13e], 0
0049557B jne 0x4a3dcc
00495581 cmp word ptr [esi + 0x140], 2
00495589 jne 0x4a3dcc
0049558F cmp word ptr [esi + 0x142], 0
00495597 jne 0x4a3dcc
0049559D push 0x1b
0049559F mov ecx, esi
004955A1 call 0x439490
004955A6 fldz 
004955A8 fst dword ptr [esp + 0x564]
004955AF push 3
004955B1 fstp dword ptr [esp + 0x56c]
004955B8 lea ecx, [esp + 0x568]
004955BF fld dword ptr [0x871538]
004955C5 push ecx
004955C6 fstp dword ptr [esp + 0x574]
004955CD push 1
004955CF movzx eax, byte ptr [esi + 0x104]
004955D6 fld dword ptr [esi + 0xf0]
004955DC fadd qword ptr [0x85bc20]
004955E2 movsx edx, al
004955E5 imul edx, edx, 0x96
004955EB fstp dword ptr [esp + 0x20]
004955EF fld dword ptr [esp + 0x20]
004955F3 push eax
004955F4 sub esp, 8
004955F7 mov dword ptr [esp + 0x2c], edx
004955FB mov ecx, esi
004955FD fstp dword ptr [esp + 4]
00495601 fild dword ptr [esp + 0x2c]
00495605 fadd dword ptr [esi + 0xec]
0049560B fstp dword ptr [esp + 0x2c]
0049560F fld dword ptr [esp + 0x2c]
00495613 fstp dword ptr [esp]
00495616 push 0x350
0049561B call 0x46eb30
00495620 pop edi
00495621 pop esi
00495622 pop ebp
00495623 pop ebx
00495624 mov esp, ebp
00495626 pop ebp
00495627 ret 

00487EA0 sub esp, 8
00487EA3 push esi
00487EA4 mov esi, ecx
00487EA6 fld dword ptr [esi + 0xf0]
00487EAC fstp qword ptr [esp + 4]
00487EB0 call 0x4397f0
00487EB5 fcomp qword ptr [esp + 4]
00487EB9 fnstsw ax
00487EBB test ah, 1
00487EBE jne 0x487ee2
00487EC0 fldz 
00487EC2 fcomp dword ptr [esi + 0xf8]
00487EC8 fnstsw ax
00487ECA test ah, 0x41
00487ECD jne 0x487ee2
00487ECF cmp byte ptr [esi + 0x4c4], 0
00487ED6 jne 0x487ee2
00487ED8 mov eax, 1
00487EDD pop esi
00487EDE add esp, 8
00487EE1 ret 
00487EE2 xor eax, eax
00487EE4 pop esi
00487EE5 add esp, 8
00487EE8 ret 
00487EE9 int3 
00487EEA int3 
00487EEB int3 
00487EEC int3 
00487EED int3 
00487EEE int3 
00487EEF int3 
00487EF0 fldz 
00487EF2 sub esp, 0x1c
00487EF5 push ebx
00487EF6 push ebp
00487EF7 push esi
00487EF8 mov esi, ecx
00487EFA movzx eax, word ptr [esi + 0x524]
00487F01 xor ebx, ebx
00487F03 cmp ax, bx
00487F06 push edi
00487F07 jle 0x487fcf
00487F0D cmp word ptr [esi + 0x4a8], bx
00487F14 jne 0x487fcf
00487F1A cmp word ptr [esi + 0x196], bx
00487F21 jne 0x487fcf
00487F27 movsx eax, ax
00487F2A cdq 
00487F2B mov ecx, 0xf
00487F30 idiv ecx
00487F32 test edx, edx
00487F34 jne 0x487fcf
00487F3A fst dword ptr [esp + 0x20]
00487F3E push 3
00487F40 fst dword ptr [esp + 0x28]
00487F44 lea edx, [esp + 0x24]
00487F48 fstp dword ptr [esp + 0x2c]
00487F4C push edx
00487F4D fld dword ptr [esi + 0xec]
00487F53 push 1
00487F55 fadd qword ptr [0x857b20]
00487F5B push 1
00487F5D push 0x96
00487F62 fstp qword ptr [esp + 0x2c]
00487F66 call 0x4099f0
00487F6B test eax, eax
00487F6D mov dword ptr [esp + 0x28], eax
00487F71 fild dword ptr [esp + 0x28]
00487F75 jge 0x487f7d
00487F77 fadd dword ptr [0x871554]
00487F7D fld dword ptr [esi + 0xf0]
00487F83 fadd qword ptr [0x857b20]
00487F89 faddp st(1)
00487F8B fstp dword ptr [esp + 0x24]
004957C4 mov edx, dword ptr [esi]
004957C6 mov eax, dword ptr [edx + 0x14]
004957C9 mov ecx, esi
004957CB call eax
004957CD pop edi
004957CE pop esi
004957CF pop ebp
004957D0 pop ebx
004957D1 mov esp, ebp
004957D3 pop ebp
004957D4 ret 
004957D5 fstp st(0)
004957D7 mov ecx, esi
0049D671 mov eax, dword ptr [esi]
0049D673 mov edx, dword ptr [eax + 0x14]
0049D676 mov ecx, esi
0049D678 call edx
0049D67A pop edi
0049D67B pop esi
0049D67C pop ebp
0049D67D pop ebx
0049D67E mov esp, ebp
0049D680 pop ebp
0049D681 ret 
0049D682 mov ecx, esi
0049D684 fstp st(0)
0049D686 call 0x487ca0

; Air neutral 9
004910BF fldz 
004910C1 fcomp dword ptr [esi + 0x100]
004910C7 fnstsw ax
004910C9 test ah, 0x44
004910CC jp 0x4910da
004910CE fld dword ptr [0x85bc6c]
004910D4 fstp dword ptr [esi + 0x100]
004910DA fld dword ptr [esi + 0xf8]
004910E0 mov ecx, esi
004910E2 fsub dword ptr [esi + 0x100]
004910E8 fstp dword ptr [esi + 0xf8]
004910EE call 0x487ea0
004910F3 test al, al
004910F5 je 0x491120
004910F7 mov edx, dword ptr [esi]
004910F9 mov eax, dword ptr [edx + 8]
004910FC push 0xa
004910FE mov ecx, esi
00491100 call eax
00491102 mov ecx, esi
00491104 call 0x4397f0
00491109 fstp dword ptr [esi + 0xf0]
0049110F mov ecx, esi
00491111 call 0x4636b0
00491116 pop edi
00491117 pop esi
00491118 pop ebp
00491119 pop ebx
0049111A mov esp, ebp
0049111C pop ebp
0049111D ret 
0049111E fstp st(0)
00491120 mov ecx, esi
00491122 call 0x438c60
00491127 pop edi
00491128 pop esi
00491129 pop ebp
0049112A pop ebx
0049112B mov esp, ebp
0049112D pop ebp
0049112E ret 
0049112F mov ecx, esi
00491131 call 0x487ca0
00491136 mov ecx, esi
00491138 call 0x4636b0
0049113D mov ecx, esi
0049113F call 0x438c60
00491144 test al, al
00491146 je 0x4a3dcc
0049114C cmp dword ptr [esi + 0x758], 0
00491153 mov edx, dword ptr [esi]
00491155 mov eax, dword ptr [edx + 8]
00491158 mov ecx, esi
0049115A jne 0x491168
0049115C push 0
0049115E call eax
00491160 pop edi
00491161 pop esi
00491162 pop ebp
00491163 pop ebx
00491164 mov esp, ebp
00491166 pop ebp
00491167 ret 
00491168 push 2
0049116A call eax
0049116C pop edi
0049116D pop esi
0049116E pop ebp
0049116F pop ebx
00491170 mov esp, ebp
00491172 pop ebp

; ACTION 6 entry 00490EB9
00490EB9 cmp word ptr [esi + 0x13e], 0
00490EC1 jne 0x490eec
00490EC3 mov ecx, esi
00490EC5 call 0x487ca0
00490ECA cmp word ptr [esi + 0x13e], 0
00490ED2 jne 0x490eec
00490ED4 cmp byte ptr [esi + 0x49a], 0
00490EDB jne 0x490ee4
00490EDD mov ecx, esi
00490EDF call 0x4636b0
00490EE4 cmp word ptr [esi + 0x13e], 0
00490EEC jle 0x490f0f
00490EEE fld dword ptr [esi + 0xf8]
00490EF4 mov ecx, esi
00490EF6 fsub dword ptr [esi + 0x100]
00490EFC fstp dword ptr [esi + 0xf8]
00490F02 call 0x487ea0
00490F07 test al, al
00490F09 jne 0x4910f7
00490F0F mov ecx, esi
00490F11 call 0x438c60
00490F16 cmp dword ptr [esi + 0x144], 0
00490F1D jne 0x4a3dcc
00490F23 cmp word ptr [esi + 0x142], 0
00490F2B jne 0x4a3dcc
00490F31 cmp word ptr [esi + 0x140], 0
00490F39 jne 0x4a3dcc
00490F3F cmp word ptr [esi + 0x13e], 1
00490F47 jne 0x4a3dcc
00490F4D fldz 
00490F4F push ecx
00490F50 mov ecx, esi
00490F52 fstp dword ptr [esp]
00490F55 call 0x487740
00490F5A fld dword ptr [0x85b3b0]
00490F60 fstp dword ptr [esi + 0xf8]
00490F66 fld dword ptr [0x85bc74]
00490F6C fstp dword ptr [esi + 0x100]
00490F72 mov byte ptr [esi + 0x49a], 0
00490F79 pop edi
00490F7A pop esi
00490F7B pop ebp
00490F7C pop ebx
00490F7D mov esp, ebp
00490F7F pop ebp
00490F80 ret 
00490F81 cmp word ptr [esi + 0x13e], 0
00490F89 jne 0x490fb4
00490F8B mov ecx, esi
00490F8D call 0x487ca0
00490F92 cmp word ptr [esi + 0x13e], 0
00490F9A jne 0x490fb4
00490F9C cmp byte ptr [esi + 0x49a], 0
00490FA3 jne 0x490fac
00490FA5 mov ecx, esi
00490FA7 call 0x4636b0
00490FAC cmp word ptr [esi + 0x13e], 0
00490FB4 jle 0x490fd7
00490FB6 fld dword ptr [esi + 0xf8]
00490FBC mov ecx, esi
00490FBE fsub dword ptr [esi + 0x100]
00490FC4 fstp dword ptr [esi + 0xf8]
00490FCA call 0x487ea0
00490FCF test al, al
00490FD1 jne 0x4910f7
00490FD7 mov ecx, esi
00490FD9 call 0x438c60
00490FDE cmp dword ptr [esi + 0x144], 0
00490FE5 jne 0x4a3dcc
00490FEB cmp word ptr [esi + 0x142], 0
00490FF3 jne 0x4a3dcc
00490FF9 cmp word ptr [esi + 0x140], 0
00491001 jne 0x4a3dcc
00491007 cmp word ptr [esi + 0x13e], 1
0049100F jne 0x4a3dcc
00491015 fld dword ptr [0x867860]
0049101B jmp 0x490f4f
00491020 cmp word ptr [esi + 0x13e], 0
00491028 jne 0x491053
0049102A mov ecx, esi
0049102C call 0x487ca0
00491031 cmp word ptr [esi + 0x13e], 0
00491039 jne 0x491053
0049103B cmp byte ptr [esi + 0x49a], 0
00491042 jne 0x49104b
00491044 mov ecx, esi
00491046 call 0x4636b0
0049104B cmp word ptr [esi + 0x13e], 0
00491053 jle 0x491076
00491055 fld dword ptr [esi + 0xf8]
0049105B mov ecx, esi
0049105D fsub dword ptr [esi + 0x100]
00491063 fstp dword ptr [esi + 0xf8]
00491069 call 0x487ea0
0049106E test al, al
00491070 jne 0x4910f7
00491076 mov ecx, esi
00491078 call 0x438c60
0049107D cmp dword ptr [esi + 0x144], 0
00491084 jne 0x4a3dcc
0049108A cmp word ptr [esi + 0x142], 0
00491092 jne 0x4a3dcc
00491098 cmp word ptr [esi + 0x140], 0
004910A0 jne 0x4a3dcc
004910A6 cmp word ptr [esi + 0x13e], 1
004910AE jne 0x4a3dcc
004910B4 fld dword ptr [0x85bc70]
004910BA jmp 0x490f4f
004910BF fldz 
004910C1 fcomp dword ptr [esi + 0x100]
004910C7 fnstsw ax
004910C9 test ah, 0x44
004910CC jp 0x4910da
004910CE fld dword ptr [0x85bc6c]
004910D4 fstp dword ptr [esi + 0x100]
004910DA fld dword ptr [esi + 0xf8]
004910E0 mov ecx, esi
004910E2 fsub dword ptr [esi + 0x100]
004910E8 fstp dword ptr [esi + 0xf8]
004910EE call 0x487ea0
004910F3 test al, al
004910F5 je 0x491120
004910F7 mov edx, dword ptr [esi]
004910F9 mov eax, dword ptr [edx + 8]
004910FC push 0xa
004910FE mov ecx, esi
00491100 call eax
00491102 mov ecx, esi
00491104 call 0x4397f0
00491109 fstp dword ptr [esi + 0xf0]
0049110F mov ecx, esi
00491111 call 0x4636b0
00491116 pop edi
00491117 pop esi
00491118 pop ebp
00491119 pop ebx
0049111A mov esp, ebp
0049111C pop ebp
0049111D ret 
0049111E fstp st(0)
00491120 mov ecx, esi
00491122 call 0x438c60
00491127 pop edi
00491128 pop esi
00491129 pop ebp
0049112A pop ebx
0049112B mov esp, ebp
0049112D pop ebp
0049112E ret 
0049112F mov ecx, esi
00491131 call 0x487ca0
00491136 mov ecx, esi
00491138 call 0x4636b0
0049113D mov ecx, esi
; ACTION 7 entry 00490F81
00490F81 cmp word ptr [esi + 0x13e], 0
00490F89 jne 0x490fb4
00490F8B mov ecx, esi
00490F8D call 0x487ca0
00490F92 cmp word ptr [esi + 0x13e], 0
00490F9A jne 0x490fb4
00490F9C cmp byte ptr [esi + 0x49a], 0
00490FA3 jne 0x490fac
00490FA5 mov ecx, esi
00490FA7 call 0x4636b0
00490FAC cmp word ptr [esi + 0x13e], 0
00490FB4 jle 0x490fd7
00490FB6 fld dword ptr [esi + 0xf8]
00490FBC mov ecx, esi
00490FBE fsub dword ptr [esi + 0x100]
00490FC4 fstp dword ptr [esi + 0xf8]
00490FCA call 0x487ea0
00490FCF test al, al
00490FD1 jne 0x4910f7
00490FD7 mov ecx, esi
00490FD9 call 0x438c60
00490FDE cmp dword ptr [esi + 0x144], 0
00490FE5 jne 0x4a3dcc
00490FEB cmp word ptr [esi + 0x142], 0
00490FF3 jne 0x4a3dcc
00490FF9 cmp word ptr [esi + 0x140], 0
00491001 jne 0x4a3dcc
00491007 cmp word ptr [esi + 0x13e], 1
0049100F jne 0x4a3dcc
00491015 fld dword ptr [0x867860]
0049101B jmp 0x490f4f
00491020 cmp word ptr [esi + 0x13e], 0
00491028 jne 0x491053
0049102A mov ecx, esi
0049102C call 0x487ca0
00491031 cmp word ptr [esi + 0x13e], 0
00491039 jne 0x491053
0049103B cmp byte ptr [esi + 0x49a], 0
00491042 jne 0x49104b
00491044 mov ecx, esi
00491046 call 0x4636b0
0049104B cmp word ptr [esi + 0x13e], 0
00491053 jle 0x491076
00491055 fld dword ptr [esi + 0xf8]
0049105B mov ecx, esi
0049105D fsub dword ptr [esi + 0x100]
00491063 fstp dword ptr [esi + 0xf8]
00491069 call 0x487ea0
0049106E test al, al
00491070 jne 0x4910f7
00491076 mov ecx, esi
00491078 call 0x438c60
0049107D cmp dword ptr [esi + 0x144], 0
00491084 jne 0x4a3dcc
0049108A cmp word ptr [esi + 0x142], 0
00491092 jne 0x4a3dcc
00491098 cmp word ptr [esi + 0x140], 0
004910A0 jne 0x4a3dcc
004910A6 cmp word ptr [esi + 0x13e], 1
004910AE jne 0x4a3dcc
004910B4 fld dword ptr [0x85bc70]
004910BA jmp 0x490f4f
004910BF fldz 
004910C1 fcomp dword ptr [esi + 0x100]
004910C7 fnstsw ax
004910C9 test ah, 0x44
004910CC jp 0x4910da
004910CE fld dword ptr [0x85bc6c]
004910D4 fstp dword ptr [esi + 0x100]
004910DA fld dword ptr [esi + 0xf8]
004910E0 mov ecx, esi
004910E2 fsub dword ptr [esi + 0x100]
004910E8 fstp dword ptr [esi + 0xf8]
004910EE call 0x487ea0
004910F3 test al, al
004910F5 je 0x491120
004910F7 mov edx, dword ptr [esi]
004910F9 mov eax, dword ptr [edx + 8]
004910FC push 0xa
004910FE mov ecx, esi
00491100 call eax
00491102 mov ecx, esi
00491104 call 0x4397f0
00491109 fstp dword ptr [esi + 0xf0]
0049110F mov ecx, esi
00491111 call 0x4636b0
00491116 pop edi
00491117 pop esi
00491118 pop ebp
00491119 pop ebx
0049111A mov esp, ebp
0049111C pop ebp
0049111D ret 
0049111E fstp st(0)
00491120 mov ecx, esi
00491122 call 0x438c60
00491127 pop edi
00491128 pop esi
00491129 pop ebp
0049112A pop ebx
0049112B mov esp, ebp
0049112D pop ebp
0049112E ret 
0049112F mov ecx, esi
00491131 call 0x487ca0
00491136 mov ecx, esi
00491138 call 0x4636b0
0049113D mov ecx, esi
0049113F call 0x438c60
00491144 test al, al
00491146 je 0x4a3dcc
0049114C cmp dword ptr [esi + 0x758], 0
00491153 mov edx, dword ptr [esi]
00491155 mov eax, dword ptr [edx + 8]
00491158 mov ecx, esi
0049115A jne 0x491168
0049115C push 0
0049115E call eax
00491160 pop edi
00491161 pop esi
00491162 pop ebp
00491163 pop ebx
00491164 mov esp, ebp
00491166 pop ebp
00491167 ret 
00491168 push 2
0049116A call eax
0049116C pop edi
0049116D pop esi
0049116E pop ebp
0049116F pop ebx
00491170 mov esp, ebp
00491172 pop ebp
00491173 ret 
00491174 cmp dword ptr [esi + 0x144], 0
0049117B jne 0x4911e2
0049117D cmp word ptr [esi + 0x142], 0
00491185 jne 0x4911e2
00491187 cmp word ptr [esi + 0x140], 0
0049118F jne 0x4911e2
00491191 cmp word ptr [esi + 0x13e], dx
00491198 jne 0x491202
0049119A cmp word ptr [esi + 0x890], 0
004911A2 jne 0x4911e2
004911A4 push 0
004911A6 mov word ptr [esi + 0x890], 1
004911AF fld dword ptr [esi + 0xf0]
004911B5 movzx ecx, byte ptr [esi + 0x104]
004911BC push 0
004911BE push 1
004911C0 push ecx
004911C1 sub esp, 8
004911C4 mov ecx, esi
004911C6 fstp dword ptr [esp + 4]
004911CA fld dword ptr [esi + 0xec]
004911D0 fstp dword ptr [esp]
004911D3 push 0x3b7
004911D8 call 0x46eb30
004911DD mov edx, 1
004911E2 cmp word ptr [esi + 0x13e], dx
004911E9 jne 0x491202
004911EB fld dword ptr [0x8589f0]
004911F1 fcomp dword ptr [esi + 0xf8]
004911F7 fnstsw ax
004911F9 test ah, 0x41
004911FC je 0x4957c4
00491202 fld dword ptr [esi + 0xf8]
; ACTION 8 entry 00491020
00491020 cmp word ptr [esi + 0x13e], 0
00491028 jne 0x491053
0049102A mov ecx, esi
0049102C call 0x487ca0
00491031 cmp word ptr [esi + 0x13e], 0
00491039 jne 0x491053
0049103B cmp byte ptr [esi + 0x49a], 0
00491042 jne 0x49104b
00491044 mov ecx, esi
00491046 call 0x4636b0
0049104B cmp word ptr [esi + 0x13e], 0
00491053 jle 0x491076
00491055 fld dword ptr [esi + 0xf8]
0049105B mov ecx, esi
0049105D fsub dword ptr [esi + 0x100]
00491063 fstp dword ptr [esi + 0xf8]
00491069 call 0x487ea0
0049106E test al, al
00491070 jne 0x4910f7
00491076 mov ecx, esi
00491078 call 0x438c60
0049107D cmp dword ptr [esi + 0x144], 0
00491084 jne 0x4a3dcc
0049108A cmp word ptr [esi + 0x142], 0
00491092 jne 0x4a3dcc
00491098 cmp word ptr [esi + 0x140], 0
004910A0 jne 0x4a3dcc
004910A6 cmp word ptr [esi + 0x13e], 1
004910AE jne 0x4a3dcc
004910B4 fld dword ptr [0x85bc70]
004910BA jmp 0x490f4f
004910BF fldz 
004910C1 fcomp dword ptr [esi + 0x100]
004910C7 fnstsw ax
004910C9 test ah, 0x44
004910CC jp 0x4910da
004910CE fld dword ptr [0x85bc6c]
004910D4 fstp dword ptr [esi + 0x100]
004910DA fld dword ptr [esi + 0xf8]
004910E0 mov ecx, esi
004910E2 fsub dword ptr [esi + 0x100]
004910E8 fstp dword ptr [esi + 0xf8]
004910EE call 0x487ea0
004910F3 test al, al
004910F5 je 0x491120
004910F7 mov edx, dword ptr [esi]
004910F9 mov eax, dword ptr [edx + 8]
004910FC push 0xa
004910FE mov ecx, esi
00491100 call eax
00491102 mov ecx, esi
00491104 call 0x4397f0
00491109 fstp dword ptr [esi + 0xf0]
0049110F mov ecx, esi
00491111 call 0x4636b0
00491116 pop edi
00491117 pop esi
00491118 pop ebp
00491119 pop ebx
0049111A mov esp, ebp
0049111C pop ebp
0049111D ret 
0049111E fstp st(0)
00491120 mov ecx, esi
00491122 call 0x438c60
00491127 pop edi
00491128 pop esi
00491129 pop ebp
0049112A pop ebx
0049112B mov esp, ebp
0049112D pop ebp
0049112E ret 
0049112F mov ecx, esi
00491131 call 0x487ca0
00491136 mov ecx, esi
00491138 call 0x4636b0
0049113D mov ecx, esi
0049113F call 0x438c60
00491144 test al, al
00491146 je 0x4a3dcc
0049114C cmp dword ptr [esi + 0x758], 0
00491153 mov edx, dword ptr [esi]
00491155 mov eax, dword ptr [edx + 8]
00491158 mov ecx, esi
0049115A jne 0x491168
0049115C push 0
0049115E call eax
00491160 pop edi
00491161 pop esi
00491162 pop ebp
00491163 pop ebx
00491164 mov esp, ebp
00491166 pop ebp
00491167 ret 
00491168 push 2
0049116A call eax
0049116C pop edi
0049116D pop esi
0049116E pop ebp
0049116F pop ebx
00491170 mov esp, ebp
00491172 pop ebp
00491173 ret 
00491174 cmp dword ptr [esi + 0x144], 0
0049117B jne 0x4911e2
0049117D cmp word ptr [esi + 0x142], 0
00491185 jne 0x4911e2
00491187 cmp word ptr [esi + 0x140], 0
0049118F jne 0x4911e2
00491191 cmp word ptr [esi + 0x13e], dx
00491198 jne 0x491202
0049119A cmp word ptr [esi + 0x890], 0
004911A2 jne 0x4911e2
004911A4 push 0
004911A6 mov word ptr [esi + 0x890], 1
004911AF fld dword ptr [esi + 0xf0]
004911B5 movzx ecx, byte ptr [esi + 0x104]
004911BC push 0
004911BE push 1
004911C0 push ecx
004911C1 sub esp, 8
004911C4 mov ecx, esi
004911C6 fstp dword ptr [esp + 4]
004911CA fld dword ptr [esi + 0xec]
004911D0 fstp dword ptr [esp]
004911D3 push 0x3b7
004911D8 call 0x46eb30
004911DD mov edx, 1
004911E2 cmp word ptr [esi + 0x13e], dx
004911E9 jne 0x491202
004911EB fld dword ptr [0x8589f0]
004911F1 fcomp dword ptr [esi + 0xf8]
004911F7 fnstsw ax
004911F9 test ah, 0x41
004911FC je 0x4957c4
00491202 fld dword ptr [esi + 0xf8]
00491208 fsub dword ptr [esi + 0x100]
0049120E fstp dword ptr [esp + 0x30]
00491212 fld dword ptr [esp + 0x30]
00491216 fst dword ptr [esi + 0xf8]
0049121C fldz 
0049121E fcomp st(1)
00491220 fnstsw ax
00491222 test ah, 5
00491225 jp 0x491235
00491227 fsub dword ptr [esi + 0x100]
0049122D fstp dword ptr [esi + 0xf8]
00491233 jmp 0x491237
00491235 fstp st(0)
00491237 mov ecx, esi
00491239 call 0x487ea0
0049123E test al, al
00491240 je 0x491338
00491246 cmp byte ptr [esi + 0x80c], 0
0049124D je 0x4912cb
0049124F cmp dword ptr [esi + 0x52c], 0x12
00491256 jne 0x491278
00491258 movsx ecx, word ptr [0x8971cc]
0049125F mov dword ptr [esp + 0x14], ecx
00491263 fild dword ptr [esp + 0x14]
00491267 fmul qword ptr [0x858820]
0049126D call 0x820230
00491272 mov word ptr [0x8971cc], ax
00491278 fld dword ptr [esi + 0xf4]
0049127E call 0x820230
00491283 imul ax, ax, 0x64
00491287 mov word ptr [esi + 0x7d0], ax
0049128E fld dword ptr [esi + 0xf8]
00491294 call 0x820230
00491299 imul ax, ax, 0x64
0049129D mov ecx, esi
0049129F mov word ptr [esi + 0x7d2], ax
; ACTION 208 entry 00492EBB
00492EBB cmp word ptr [esi + 0x13e], 0
00492EC3 jne 0x492ecc
00492EC5 mov ecx, esi
00492EC7 call 0x487ca0
00492ECC mov ecx, esi
00492ECE call 0x487ea0
00492ED3 test al, al
00492ED5 mov ecx, esi
00492ED7 je 0x492ee5
00492ED9 mov edx, dword ptr [esi]
00492EDB mov eax, dword ptr [edx + 8]
00492EDE push 0xa
00492EE0 jmp 0x491100
00492EE5 call 0x463530
00492EEA test al, al
00492EEC jne 0x492efd
00492EEE fldz 
00492EF0 fcomp dword ptr [esi + 0xf8]
00492EF6 fnstsw ax
00492EF8 test ah, 5
00492EFB jp 0x492f06
00492EFD mov word ptr [esi + 0x522], 2
00492F06 cmp word ptr [esi + 0x13e], 0
00492F0E jle 0x492f45
00492F10 fld dword ptr [esi + 0xf8]
00492F16 fsub dword ptr [esi + 0x100]
00492F1C fstp dword ptr [esp + 0x30]
00492F20 fld dword ptr [esp + 0x30]
00492F24 fst dword ptr [esi + 0xf8]
00492F2A fld dword ptr [0x85b9e0]
00492F30 fcom st(1)
00492F32 fnstsw ax
00492F34 fstp st(1)
00492F36 test ah, 0x41
00492F39 jne 0x492f43
00492F3B fstp dword ptr [esi + 0xf8]
00492F41 jmp 0x492f45
00492F43 fstp st(0)
00492F45 mov edi, 1
00492F4A cmp word ptr [esi + 0x13e], di
00492F51 jne 0x493018
00492F57 mov eax, dword ptr [esi + 0x144]
00492F5D cdq 
00492F5E mov ecx, 5
00492F63 idiv ecx
00492F65 test edx, edx
00492F67 jne 0x492ff1
00492F6D fld dword ptr [esi + 0xec]
00492F73 movzx edx, byte ptr [esi + 0x104]
00492F7A fadd qword ptr [0x857990]
00492F80 push edi
00492F81 push edx
00492F82 fstp qword ptr [esp + 0x20]
00492F86 call 0x4098d0
00492F8B xor edx, edx
00492F8D mov ecx, 0xc8
00492F92 div ecx
00492F94 test edx, edx
00492F96 mov dword ptr [esp + 0x28], edx
00492F9A fild dword ptr [esp + 0x28]
00492F9E jge 0x492fa6
00492FA0 fadd dword ptr [0x871554]
00492FA6 fadd dword ptr [esi + 0xf0]
00492FAC push ecx
00492FAD fstp dword ptr [esp + 0x20]
00492FB1 fld dword ptr [esp + 0x20]
00492FB5 fstp dword ptr [esp]
00492FB8 call 0x4098d0
00492FBD xor edx, edx
00492FBF mov ecx, 0x64
00492FC4 div ecx
00492FC6 test edx, edx
00492FC8 mov dword ptr [esp + 0x2c], edx
00492FCC fild dword ptr [esp + 0x2c]
00492FD0 jge 0x492fd8
00492FD2 fadd dword ptr [0x871554]
00492FD8 fsubr qword ptr [esp + 0x24]
00492FDC fstp dword ptr [esp + 0x20]
00492FE0 fld dword ptr [esp + 0x20]
00492FE4 push ecx
00492FE5 fstp dword ptr [esp]
00492FE8 push 0x7b
00492FEA mov ecx, esi
00492FEC call 0x438ce0
00492FF1 cmp word ptr [esi + 0x13e], di
00492FF8 jne 0x493018
00492FFA fld dword ptr [0x867860]
00493000 fcomp dword ptr [esi + 0xf8]
00493006 fnstsw ax
00493008 test ah, 0x41
0049300B jne 0x493018
0049300D mov edx, dword ptr [esi]
0049300F mov eax, dword ptr [edx + 0xc]
00493012 push 2
00493014 mov ecx, esi
00493016 call eax
00493018 mov ecx, esi
0049301A call 0x438c60
0049301F cmp dword ptr [esi + 0x144], 0
00493026 jne 0x4a3dcc
0049302C cmp word ptr [esi + 0x142], 0
00493034 jne 0x4a3dcc
0049303A cmp word ptr [esi + 0x140], 0
00493042 jne 0x4a3dcc
00493048 cmp word ptr [esi + 0x13e], di
0049304F jne 0x4a3dcc
00493055 fldz 
00493057 push ecx
00493058 mov ecx, esi
0049305A fstp dword ptr [esp]
0049305D call 0x487740
00493062 fld dword ptr [0x85ae94]
00493068 fstp dword ptr [esi + 0xf8]
0049306E push edi
0049306F fld dword ptr [0x85bc48]
00493075 fstp dword ptr [esi + 0x100]
0049307B mov byte ptr [esi + 0x49a], 0
00493082 movzx ecx, byte ptr [esi + 0x104]
00493089 push ecx
0049308A fld dword ptr [esi + 0xf0]
00493090 sub esp, 8
00493093 fstp dword ptr [esp + 4]
00493097 mov ecx, esi
00493099 fld dword ptr [esi + 0xec]
0049309F fstp dword ptr [esp]
004930A2 push 0x3f
004930A4 call 0x438ce0
004930A9 pop edi
004930AA pop esi
004930AB pop ebp
004930AC pop ebx
004930AD mov esp, ebp
004930AF pop ebp
004930B0 ret 
004930B1 cmp word ptr [esi + 0x13e], 0
004930B9 jne 0x4930c2
004930BB mov ecx, esi
004930BD call 0x487ca0
004930C2 mov ecx, esi
004930C4 call 0x487ea0
004930C9 test al, al
004930CB mov ecx, esi
004930CD jne 0x492ed9
004930D3 call 0x463530
004930D8 test al, al
004930DA jne 0x4930eb
004930DC fldz 
004930DE fcomp dword ptr [esi + 0xf8]
004930E4 fnstsw ax
004930E6 test ah, 5
004930E9 jp 0x4930f4
004930EB mov word ptr [esi + 0x522], 2
004930F4 cmp word ptr [esi + 0x13e], 0
004930FC jle 0x493133
004930FE fld dword ptr [esi + 0xf8]
00493104 fsub dword ptr [esi + 0x100]
0049310A fstp dword ptr [esp + 0x30]
0049310E fld dword ptr [esp + 0x30]
00493112 fst dword ptr [esi + 0xf8]
00493118 fld dword ptr [0x85b9e0]
0049311E fcom st(1)
00493120 fnstsw ax
00493122 fstp st(1)
00493124 test ah, 0x41
00493127 jne 0x493131
00493129 fstp dword ptr [esi + 0xf8]
0049312F jmp 0x493133
00493131 fstp st(0)
00493133 mov edi, 1
00493138 cmp word ptr [esi + 0x13e], di
0049313F jne 0x49315f
; ACTION 209 entry 004930B1
004930B1 cmp word ptr [esi + 0x13e], 0
004930B9 jne 0x4930c2
004930BB mov ecx, esi
004930BD call 0x487ca0
004930C2 mov ecx, esi
004930C4 call 0x487ea0
004930C9 test al, al
004930CB mov ecx, esi
004930CD jne 0x492ed9
004930D3 call 0x463530
004930D8 test al, al
004930DA jne 0x4930eb
004930DC fldz 
004930DE fcomp dword ptr [esi + 0xf8]
004930E4 fnstsw ax
004930E6 test ah, 5
004930E9 jp 0x4930f4
004930EB mov word ptr [esi + 0x522], 2
004930F4 cmp word ptr [esi + 0x13e], 0
004930FC jle 0x493133
004930FE fld dword ptr [esi + 0xf8]
00493104 fsub dword ptr [esi + 0x100]
0049310A fstp dword ptr [esp + 0x30]
0049310E fld dword ptr [esp + 0x30]
00493112 fst dword ptr [esi + 0xf8]
00493118 fld dword ptr [0x85b9e0]
0049311E fcom st(1)
00493120 fnstsw ax
00493122 fstp st(1)
00493124 test ah, 0x41
00493127 jne 0x493131
00493129 fstp dword ptr [esi + 0xf8]
0049312F jmp 0x493133
00493131 fstp st(0)
00493133 mov edi, 1
00493138 cmp word ptr [esi + 0x13e], di
0049313F jne 0x49315f
00493141 fld dword ptr [0x867860]
00493147 fcomp dword ptr [esi + 0xf8]
0049314D fnstsw ax
0049314F test ah, 0x41
00493152 jne 0x49315f
00493154 mov edx, dword ptr [esi]
00493156 mov eax, dword ptr [edx + 0xc]
00493159 push 2
0049315B mov ecx, esi
0049315D call eax
0049315F mov ecx, esi
00493161 call 0x438c60
00493166 cmp dword ptr [esi + 0x144], 0
0049316D jne 0x4a3dcc
00493173 cmp word ptr [esi + 0x142], 0
0049317B jne 0x4a3dcc
00493181 cmp word ptr [esi + 0x140], 0
00493189 jne 0x4a3dcc
0049318F cmp word ptr [esi + 0x13e], di
00493196 jne 0x4a3dcc
0049319C fld dword ptr [0x867810]
004931A2 push ecx
004931A3 mov ecx, esi
004931A5 fstp dword ptr [esp]
004931A8 call 0x487740
004931AD fld dword ptr [0x85b9d0]
004931B3 jmp 0x493068
004931B8 cmp word ptr [esi + 0x13e], 0
004931C0 jne 0x4931c9
004931C2 mov ecx, esi
004931C4 call 0x487ca0
004931C9 mov ecx, esi
004931CB call 0x487ea0
004931D0 test al, al
004931D2 mov ecx, esi
004931D4 jne 0x492ed9
004931DA call 0x463530
004931DF test al, al
004931E1 jne 0x4931f2
004931E3 fldz 
004931E5 fcomp dword ptr [esi + 0xf8]
004931EB fnstsw ax
004931ED test ah, 5
004931F0 jp 0x4931fb
004931F2 mov word ptr [esi + 0x522], 2
004931FB cmp word ptr [esi + 0x13e], 0
00493203 jle 0x49323a
00493205 fld dword ptr [esi + 0xf8]
0049320B fsub dword ptr [esi + 0x100]
00493211 fstp dword ptr [esp + 0x30]
00493215 fld dword ptr [esp + 0x30]
00493219 fst dword ptr [esi + 0xf8]
0049321F fld dword ptr [0x85b9e0]
00493225 fcom st(1)
00493227 fnstsw ax
00493229 fstp st(1)
0049322B test ah, 0x41
0049322E jne 0x493238
00493230 fstp dword ptr [esi + 0xf8]
00493236 jmp 0x49323a
00493238 fstp st(0)
0049323A mov edi, 1
0049323F cmp word ptr [esi + 0x13e], di
00493246 jne 0x493266
00493248 fld dword ptr [0x867860]
0049324E fcomp dword ptr [esi + 0xf8]
00493254 fnstsw ax
00493256 test ah, 0x41
00493259 jne 0x493266
0049325B mov edx, dword ptr [esi]
0049325D mov eax, dword ptr [edx + 0xc]
00493260 push 2
00493262 mov ecx, esi
00493264 call eax
00493266 mov ecx, esi
00493268 call 0x438c60
0049326D cmp dword ptr [esi + 0x144], 0
00493274 jne 0x4a3dcc
0049327A cmp word ptr [esi + 0x142], 0
00493282 jne 0x4a3dcc
00493288 cmp word ptr [esi + 0x140], 0
00493290 jne 0x4a3dcc
00493296 cmp word ptr [esi + 0x13e], di
0049329D jne 0x4a3dcc
004932A3 fld dword ptr [0x85ac54]
004932A9 jmp 0x4931a2
004932AE cmp word ptr [esi + 0x13e], 0
004932B6 jne 0x4932bf
004932B8 mov ecx, esi
004932BA call 0x487ca0
004932BF mov ecx, esi
004932C1 call 0x487ea0
004932C6 test al, al
004932C8 mov ecx, esi
004932CA jne 0x492ed9
004932D0 call 0x463530
004932D5 test al, al
004932D7 jne 0x4932e8
004932D9 fldz 
004932DB fcomp dword ptr [esi + 0xf8]
004932E1 fnstsw ax
004932E3 test ah, 5
004932E6 jp 0x4932f1
004932E8 mov word ptr [esi + 0x522], 2
004932F1 cmp word ptr [esi + 0x13e], 0
004932F9 jle 0x493330
004932FB fld dword ptr [esi + 0xf8]
00493301 fsub dword ptr [esi + 0x100]
00493307 fstp dword ptr [esp + 0x30]
0049330B fld dword ptr [esp + 0x30]
0049330F fst dword ptr [esi + 0xf8]
00493315 fld dword ptr [0x85b9e0]
0049331B fcom st(1)
0049331D fnstsw ax
0049331F fstp st(1)
00493321 test ah, 0x41
00493324 jne 0x49332e
00493326 fstp dword ptr [esi + 0xf8]
0049332C jmp 0x493330
0049332E fstp st(0)
00493330 mov edi, 1
; ACTION 210 entry 004931B8
004931B8 cmp word ptr [esi + 0x13e], 0
004931C0 jne 0x4931c9
004931C2 mov ecx, esi
004931C4 call 0x487ca0
004931C9 mov ecx, esi
004931CB call 0x487ea0
004931D0 test al, al
004931D2 mov ecx, esi
004931D4 jne 0x492ed9
004931DA call 0x463530
004931DF test al, al
004931E1 jne 0x4931f2
004931E3 fldz 
004931E5 fcomp dword ptr [esi + 0xf8]
004931EB fnstsw ax
004931ED test ah, 5
004931F0 jp 0x4931fb
004931F2 mov word ptr [esi + 0x522], 2
004931FB cmp word ptr [esi + 0x13e], 0
00493203 jle 0x49323a
00493205 fld dword ptr [esi + 0xf8]
0049320B fsub dword ptr [esi + 0x100]
00493211 fstp dword ptr [esp + 0x30]
00493215 fld dword ptr [esp + 0x30]
00493219 fst dword ptr [esi + 0xf8]
0049321F fld dword ptr [0x85b9e0]
00493225 fcom st(1)
00493227 fnstsw ax
00493229 fstp st(1)
0049322B test ah, 0x41
0049322E jne 0x493238
00493230 fstp dword ptr [esi + 0xf8]
00493236 jmp 0x49323a
00493238 fstp st(0)
0049323A mov edi, 1
0049323F cmp word ptr [esi + 0x13e], di
00493246 jne 0x493266
00493248 fld dword ptr [0x867860]
0049324E fcomp dword ptr [esi + 0xf8]
00493254 fnstsw ax
00493256 test ah, 0x41
00493259 jne 0x493266
0049325B mov edx, dword ptr [esi]
0049325D mov eax, dword ptr [edx + 0xc]
00493260 push 2
00493262 mov ecx, esi
00493264 call eax
00493266 mov ecx, esi
00493268 call 0x438c60
0049326D cmp dword ptr [esi + 0x144], 0
00493274 jne 0x4a3dcc
0049327A cmp word ptr [esi + 0x142], 0
00493282 jne 0x4a3dcc
00493288 cmp word ptr [esi + 0x140], 0
00493290 jne 0x4a3dcc
00493296 cmp word ptr [esi + 0x13e], di
0049329D jne 0x4a3dcc
004932A3 fld dword ptr [0x85ac54]
004932A9 jmp 0x4931a2
004932AE cmp word ptr [esi + 0x13e], 0
004932B6 jne 0x4932bf
004932B8 mov ecx, esi
004932BA call 0x487ca0
004932BF mov ecx, esi
004932C1 call 0x487ea0
004932C6 test al, al
004932C8 mov ecx, esi
004932CA jne 0x492ed9
004932D0 call 0x463530
004932D5 test al, al
004932D7 jne 0x4932e8
004932D9 fldz 
004932DB fcomp dword ptr [esi + 0xf8]
004932E1 fnstsw ax
004932E3 test ah, 5
004932E6 jp 0x4932f1
004932E8 mov word ptr [esi + 0x522], 2
004932F1 cmp word ptr [esi + 0x13e], 0
004932F9 jle 0x493330
004932FB fld dword ptr [esi + 0xf8]
00493301 fsub dword ptr [esi + 0x100]
00493307 fstp dword ptr [esp + 0x30]
0049330B fld dword ptr [esp + 0x30]
0049330F fst dword ptr [esi + 0xf8]
00493315 fld dword ptr [0x85b9e0]
0049331B fcom st(1)
0049331D fnstsw ax
0049331F fstp st(1)
00493321 test ah, 0x41
00493324 jne 0x49332e
00493326 fstp dword ptr [esi + 0xf8]
0049332C jmp 0x493330
0049332E fstp st(0)
00493330 mov edi, 1
00493335 cmp word ptr [esi + 0x13e], di
0049333C jne 0x4933dc
00493342 mov eax, dword ptr [esi + 0x144]
00493348 cdq 
00493349 mov ecx, 5
0049334E idiv ecx
00493350 test edx, edx
00493352 jne 0x4933dc
00493358 fld dword ptr [esi + 0xec]
0049335E movzx edx, byte ptr [esi + 0x104]
00493365 fadd qword ptr [0x857990]
0049336B push edi
0049336C push edx
0049336D fstp qword ptr [esp + 0x20]
00493371 call 0x4098d0
00493376 xor edx, edx
00493378 mov ecx, 0xc8
0049337D div ecx
0049337F test edx, edx
00493381 mov dword ptr [esp + 0x28], edx
00493385 fild dword ptr [esp + 0x28]
00493389 jge 0x493391
0049338B fadd dword ptr [0x871554]
00493391 fadd dword ptr [esi + 0xf0]
00493397 push ecx
00493398 fstp dword ptr [esp + 0x20]
0049339C fld dword ptr [esp + 0x20]
004933A0 fstp dword ptr [esp]
004933A3 call 0x4098d0
004933A8 xor edx, edx
004933AA mov ecx, 0x64
004933AF div ecx
004933B1 test edx, edx
004933B3 mov dword ptr [esp + 0x2c], edx
004933B7 fild dword ptr [esp + 0x2c]
004933BB jge 0x4933c3
004933BD fadd dword ptr [0x871554]
004933C3 fsubr qword ptr [esp + 0x24]
004933C7 push ecx
004933C8 mov ecx, esi
004933CA fstp dword ptr [esp + 0x24]
004933CE fld dword ptr [esp + 0x24]
004933D2 fstp dword ptr [esp]
004933D5 push 0x7b
004933D7 call 0x438ce0
004933DC mov ecx, esi
004933DE call 0x438c60
004933E3 cmp dword ptr [esi + 0x144], 0
004933EA jne 0x4a3dcc
004933F0 cmp word ptr [esi + 0x142], 0
004933F8 jne 0x4a3dcc
004933FE cmp word ptr [esi + 0x140], 0
00493406 jne 0x4a3dcc
0049340C cmp word ptr [esi + 0x13e], di
00493413 jne 0x4a3dcc
00493419 fld dword ptr [0x871538]
0049341F push ecx
00493420 mov ecx, esi
00493422 fstp dword ptr [esp]
00493425 call 0x487740
0049342A fld dword ptr [0x85ae94]
00493430 fstp dword ptr [esi + 0xf8]
00493436 push edi
00493437 fld dword ptr [0x85bc48]
; ACTION 211 entry 004932AE
004932AE cmp word ptr [esi + 0x13e], 0
004932B6 jne 0x4932bf
004932B8 mov ecx, esi
004932BA call 0x487ca0
004932BF mov ecx, esi
004932C1 call 0x487ea0
004932C6 test al, al
004932C8 mov ecx, esi
004932CA jne 0x492ed9
004932D0 call 0x463530
004932D5 test al, al
004932D7 jne 0x4932e8
004932D9 fldz 
004932DB fcomp dword ptr [esi + 0xf8]
004932E1 fnstsw ax
004932E3 test ah, 5
004932E6 jp 0x4932f1
004932E8 mov word ptr [esi + 0x522], 2
004932F1 cmp word ptr [esi + 0x13e], 0
004932F9 jle 0x493330
004932FB fld dword ptr [esi + 0xf8]
00493301 fsub dword ptr [esi + 0x100]
00493307 fstp dword ptr [esp + 0x30]
0049330B fld dword ptr [esp + 0x30]
0049330F fst dword ptr [esi + 0xf8]
00493315 fld dword ptr [0x85b9e0]
0049331B fcom st(1)
0049331D fnstsw ax
0049331F fstp st(1)
00493321 test ah, 0x41
00493324 jne 0x49332e
00493326 fstp dword ptr [esi + 0xf8]
0049332C jmp 0x493330
0049332E fstp st(0)
00493330 mov edi, 1
00493335 cmp word ptr [esi + 0x13e], di
0049333C jne 0x4933dc
00493342 mov eax, dword ptr [esi + 0x144]
00493348 cdq 
00493349 mov ecx, 5
0049334E idiv ecx
00493350 test edx, edx
00493352 jne 0x4933dc
00493358 fld dword ptr [esi + 0xec]
0049335E movzx edx, byte ptr [esi + 0x104]
00493365 fadd qword ptr [0x857990]
0049336B push edi
0049336C push edx
0049336D fstp qword ptr [esp + 0x20]
00493371 call 0x4098d0
00493376 xor edx, edx
00493378 mov ecx, 0xc8
0049337D div ecx
0049337F test edx, edx
00493381 mov dword ptr [esp + 0x28], edx
00493385 fild dword ptr [esp + 0x28]
00493389 jge 0x493391
0049338B fadd dword ptr [0x871554]
00493391 fadd dword ptr [esi + 0xf0]
00493397 push ecx
00493398 fstp dword ptr [esp + 0x20]
0049339C fld dword ptr [esp + 0x20]
004933A0 fstp dword ptr [esp]
004933A3 call 0x4098d0
004933A8 xor edx, edx
004933AA mov ecx, 0x64
004933AF div ecx
004933B1 test edx, edx
004933B3 mov dword ptr [esp + 0x2c], edx
004933B7 fild dword ptr [esp + 0x2c]
004933BB jge 0x4933c3
004933BD fadd dword ptr [0x871554]
004933C3 fsubr qword ptr [esp + 0x24]
004933C7 push ecx
004933C8 mov ecx, esi
004933CA fstp dword ptr [esp + 0x24]
004933CE fld dword ptr [esp + 0x24]
004933D2 fstp dword ptr [esp]
004933D5 push 0x7b
004933D7 call 0x438ce0
004933DC mov ecx, esi
004933DE call 0x438c60
004933E3 cmp dword ptr [esi + 0x144], 0
004933EA jne 0x4a3dcc
004933F0 cmp word ptr [esi + 0x142], 0
004933F8 jne 0x4a3dcc
004933FE cmp word ptr [esi + 0x140], 0
00493406 jne 0x4a3dcc
0049340C cmp word ptr [esi + 0x13e], di
00493413 jne 0x4a3dcc
00493419 fld dword ptr [0x871538]
0049341F push ecx
00493420 mov ecx, esi
00493422 fstp dword ptr [esp]
00493425 call 0x487740
0049342A fld dword ptr [0x85ae94]
00493430 fstp dword ptr [esi + 0xf8]
00493436 push edi
00493437 fld dword ptr [0x85bc48]
0049343D fstp dword ptr [esi + 0x100]
00493443 mov byte ptr [esi + 0x49a], 0
0049344A movzx edx, byte ptr [esi + 0x104]
00493451 push edx
00493452 jmp 0x49308a
00493457 cmp word ptr [esi + 0x13e], 0
0049345F jne 0x493468
00493461 mov ecx, esi
00493463 call 0x487ca0
00493468 mov ecx, esi
0049346A call 0x487ea0
0049346F test al, al
00493471 mov ecx, esi
00493473 je 0x493483
00493475 mov eax, dword ptr [esi]
00493477 mov edx, dword ptr [eax + 8]
0049347A push 0xa
0049347C call edx
0049347E jmp 0x491102
00493483 call 0x463530
00493488 test al, al
0049348A jne 0x49349b
0049348C fldz 
0049348E fcomp dword ptr [esi + 0xf8]
00493494 fnstsw ax
00493496 test ah, 5
00493499 jp 0x4934a4
0049349B mov word ptr [esi + 0x522], 2
004934A4 cmp word ptr [esi + 0x13e], 0
004934AC jle 0x4934e3
004934AE fld dword ptr [esi + 0xf8]
004934B4 fsub dword ptr [esi + 0x100]
004934BA fstp dword ptr [esp + 0x30]
004934BE fld dword ptr [esp + 0x30]
004934C2 fst dword ptr [esi + 0xf8]
004934C8 fld dword ptr [0x85b9e0]
004934CE fcom st(1)
004934D0 fnstsw ax
004934D2 fstp st(1)
004934D4 test ah, 0x41
004934D7 jne 0x4934e1
004934D9 fstp dword ptr [esi + 0xf8]
004934DF jmp 0x4934e3
004934E1 fstp st(0)
004934E3 mov ecx, esi
004934E5 call 0x438c60
004934EA cmp dword ptr [esi + 0x144], 0
004934F1 jne 0x4a3dcc
004934F7 cmp word ptr [esi + 0x142], 0
004934FF jne 0x4a3dcc
00493505 cmp word ptr [esi + 0x140], 0
0049350D jne 0x4a3dcc
00493513 cmp word ptr [esi + 0x13e], 1
0049351B jne 0x4a3dcc
00493521 fld dword ptr [0x85bc44]
00493527 push ecx
00493528 mov ecx, esi
0049352A fstp dword ptr [esp]
0049352D call 0x487740
00493532 fld dword ptr [0x85b3b0]
; ACTION 212 entry 00493457
00493457 cmp word ptr [esi + 0x13e], 0
0049345F jne 0x493468
00493461 mov ecx, esi
00493463 call 0x487ca0
00493468 mov ecx, esi
0049346A call 0x487ea0
0049346F test al, al
00493471 mov ecx, esi
00493473 je 0x493483
00493475 mov eax, dword ptr [esi]
00493477 mov edx, dword ptr [eax + 8]
0049347A push 0xa
0049347C call edx
0049347E jmp 0x491102
00493483 call 0x463530
00493488 test al, al
0049348A jne 0x49349b
0049348C fldz 
0049348E fcomp dword ptr [esi + 0xf8]
00493494 fnstsw ax
00493496 test ah, 5
00493499 jp 0x4934a4
0049349B mov word ptr [esi + 0x522], 2
004934A4 cmp word ptr [esi + 0x13e], 0
004934AC jle 0x4934e3
004934AE fld dword ptr [esi + 0xf8]
004934B4 fsub dword ptr [esi + 0x100]
004934BA fstp dword ptr [esp + 0x30]
004934BE fld dword ptr [esp + 0x30]
004934C2 fst dword ptr [esi + 0xf8]
004934C8 fld dword ptr [0x85b9e0]
004934CE fcom st(1)
004934D0 fnstsw ax
004934D2 fstp st(1)
004934D4 test ah, 0x41
004934D7 jne 0x4934e1
004934D9 fstp dword ptr [esi + 0xf8]
004934DF jmp 0x4934e3
004934E1 fstp st(0)
004934E3 mov ecx, esi
004934E5 call 0x438c60
004934EA cmp dword ptr [esi + 0x144], 0
004934F1 jne 0x4a3dcc
004934F7 cmp word ptr [esi + 0x142], 0
004934FF jne 0x4a3dcc
00493505 cmp word ptr [esi + 0x140], 0
0049350D jne 0x4a3dcc
00493513 cmp word ptr [esi + 0x13e], 1
0049351B jne 0x4a3dcc
00493521 fld dword ptr [0x85bc44]
00493527 push ecx
00493528 mov ecx, esi
0049352A fstp dword ptr [esp]
0049352D call 0x487740
00493532 fld dword ptr [0x85b3b0]
00493538 fstp dword ptr [esi + 0xf8]
0049353E push 1
00493540 fld dword ptr [0x85bc48]
00493546 fstp dword ptr [esi + 0x100]
0049354C mov byte ptr [esi + 0x49a], 0
00493553 movzx eax, byte ptr [esi + 0x104]
0049355A push eax
0049355B jmp 0x49308a
00493560 mov ecx, esi
00493562 call 0x438c60
00493567 test al, al
00493569 jne 0x497aeb
0049356F cmp dword ptr [esi + 0x144], 0
00493576 jne 0x4935a5
00493578 cmp word ptr [esi + 0x142], 0
00493580 jne 0x4935a5
00493582 cmp word ptr [esi + 0x140], 0
0049358A jne 0x4935a5
0049358C mov ebx, 1
00493591 cmp word ptr [esi + 0x13e], bx
00493598 jne 0x4935aa
0049359A push 0x1f
0049359C mov ecx, esi
0049359E call 0x439490
004935A3 jmp 0x4935aa
004935A5 mov ebx, 1
004935AA cmp dword ptr [esi + 0x144], 0
004935B1 jne 0x4935d5
004935B3 cmp word ptr [esi + 0x142], 0
004935BB jne 0x4935d5
004935BD cmp word ptr [esi + 0x140], 0
004935C5 jne 0x4935d5
004935C7 cmp word ptr [esi + 0x13e], 6
004935CF je 0x497aeb
004935D5 mov eax, dword ptr [esi + 0x758]
004935DB movsx ecx, byte ptr [esi + 0x104]
004935E2 test eax, eax
004935E4 mov eax, dword ptr [esi + 0x754]
004935EA mov edi, 0xb4
004935EF jle 0x49361c
004935F1 imul eax, ecx
004935F4 test eax, eax
004935F6 jle 0x493603
004935F8 mov word ptr [esi + 0x7d2], 0xffd3
00493601 jmp 0x493664
00493603 xor edx, edx
00493605 test eax, eax
00493607 setge dl
0049360A sub edx, 1
0049360D and edx, 0xffffffd3
00493610 add edx, -0x5a
00493613 mov word ptr [esi + 0x7d2], dx
0049361A jmp 0x493664
0049361C jge 0x493649
0049361E imul eax, ecx
00493621 test eax, eax
00493623 jle 0x493630
00493625 mov word ptr [esi + 0x7d2], 0x2d
0049362E jmp 0x493664
00493630 xor edx, edx
00493632 test eax, eax
00493634 setge dl
00493637 sub edx, 1
0049363A and edx, 0x2d
0049363D add edx, 0x5a
00493640 mov word ptr [esi + 0x7d2], dx
00493647 jmp 0x493664
00493649 imul eax, ecx
0049364C test eax, eax
0049364E jle 0x49365b
00493650 mov word ptr [esi + 0x7d2], 0
00493659 jmp 0x493664
0049365B jge 0x493664
0049365D mov word ptr [esi + 0x7d2], di
00493664 movzx eax, word ptr [esi + 0x13e]
0049366B cmp ax, 5
0049366F je 0x493677
00493671 cmp ax, 6
00493675 jne 0x493689
00493677 fld dword ptr [esi + 0xf8]
0049367D fsub dword ptr [esi + 0x100]
00493683 fstp dword ptr [esi + 0xf8]
00493689 movzx eax, word ptr [esi + 0x13e]
00493690 test ax, ax
00493693 jle 0x493b03
00493699 cmp ax, 5
0049369D jge 0x493b03
004936A3 add word ptr [esi + 0x7d6], bx
004936AA fld dword ptr [esi + 0x7e0]
004936B0 call 0x820230
004936B5 movzx ecx, word ptr [esi + 0x7d2]
004936BC sub cx, ax
004936BF cmp cx, di
004936C2 mov word ptr [esi + 0x7d4], cx
004936C9 jle 0x4936d8
004936CB add ecx, 0xfffffe98
004936D1 mov word ptr [esi + 0x7d4], cx
004936D8 movzx eax, word ptr [esi + 0x7d4]

; ACTION 404
004967B5 mov ebp, 8
004967BA fstp st(0)
004967BC cmp word ptr [esi + 0x13e], bp
004967C3 jne 0x4967cc
004967C5 mov ecx, esi
004967C7 call 0x487ca0
004967CC fld dword ptr [esi + 0xf8]
004967D2 mov ecx, esi
004967D4 fsub dword ptr [esi + 0x100]
004967DA fstp dword ptr [esi + 0xf8]
004967E0 call 0x487ea0
004967E5 test al, al
004967E7 je 0x496828
004967E9 cmp word ptr [esi + 0x13e], bp
004967F0 jge 0x496828
004967F2 mov eax, dword ptr [esi]
004967F4 mov edx, dword ptr [eax + 0xc]
004967F7 push ebp
004967F8 mov ecx, esi
004967FA call edx
004967FC mov ecx, esi
004967FE mov byte ptr [esi + 0x49b], 0
00496805 call 0x4397f0
0049680A fstp dword ptr [esi + 0xf0]
00496810 mov ecx, esi
00496812 call 0x4636b0
00496817 mov word ptr [esi + 0x7d0], 0
00496820 pop edi
00496821 pop esi
00496822 pop ebp
00496823 pop ebx
00496824 mov esp, ebp
00496826 pop ebp
00496827 ret 
00496828 cmp word ptr [esi + 0x13e], 0
00496830 jne 0x496842
00496832 cmp dword ptr [esi + 0x760], 0
00496839 jne 0x496842
0049683B mov byte ptr [esi + 0x7f4], 0
00496842 mov ecx, esi
00496844 call 0x438c60
00496849 test al, al
0049684B je 0x496858
0049684D mov eax, dword ptr [esi]
0049684F mov edx, dword ptr [eax + 8]
00496852 push 0
00496854 mov ecx, esi
00496856 call edx
00496858 mov eax, dword ptr [esi + 0x144]
0049685E test eax, eax
00496860 jne 0x4968ef
; ACTION 406
00496DB0 mov ebx, 8
00496DB5 fstp st(0)
00496DB7 cmp word ptr [esi + 0x13e], bx
00496DBE jne 0x496dc7
00496DC0 mov ecx, esi
00496DC2 call 0x487ca0
00496DC7 fld dword ptr [esi + 0xf8]
00496DCD mov ecx, esi
00496DCF fsub dword ptr [esi + 0x100]
00496DD5 fstp dword ptr [esi + 0xf8]
00496DDB call 0x487ea0
00496DE0 test al, al
00496DE2 je 0x496e23
00496DE4 cmp word ptr [esi + 0x13e], bx
00496DEB jge 0x496e23
00496DED mov edx, dword ptr [esi]
00496DEF mov eax, dword ptr [edx + 0xc]
00496DF2 push ebx
00496DF3 mov ecx, esi
00496DF5 call eax
00496DF7 mov ecx, esi
00496DF9 mov byte ptr [esi + 0x49b], 0
00496E00 call 0x4397f0
00496E05 fstp dword ptr [esi + 0xf0]
00496E0B mov ecx, esi
00496E0D call 0x4636b0
00496E12 mov word ptr [esi + 0x7d0], 0
00496E1B pop edi
00496E1C pop esi
00496E1D pop ebp
00496E1E pop ebx
00496E1F mov esp, ebp
00496E21 pop ebp
00496E22 ret 
00496E23 cmp word ptr [esi + 0x13e], 0
00496E2B jne 0x496e3d
00496E2D cmp dword ptr [esi + 0x760], 0
00496E34 jne 0x496e3d
00496E36 mov byte ptr [esi + 0x7f4], 0
00496E3D mov ecx, esi
00496E3F call 0x438c60
00496E44 test al, al
00496E46 je 0x496e53
00496E48 mov edx, dword ptr [esi]
00496E4A mov eax, dword ptr [edx + 8]
00496E4D push 0
00496E4F mov ecx, esi
00496E51 call eax
00496E53 mov eax, dword ptr [esi + 0x144]
00496E59 test eax, eax
00496E5B jne 0x496eea
; ACTION 416
00497E76 cmp word ptr [esi + 0x13e], 3
00497E7E fstp st(0)
00497E80 jne 0x497e89
00497E82 mov ecx, esi
00497E84 call 0x487ca0
00497E89 movzx eax, word ptr [esi + 0x13e]
00497E90 test ax, ax
00497E93 jne 0x497e9f
00497E95 cmp word ptr [esi + 0x140], 4
00497E9D jge 0x497eaf
00497E9F cmp ax, 2
00497EA3 jne 0x497eff
00497EA5 cmp word ptr [esi + 0x140], 1
00497EAD jl 0x497eff
00497EAF fld dword ptr [0x85bc6c]
00497EB5 mov ecx, esi
00497EB7 fstp dword ptr [esi + 0x100]
00497EBD fld dword ptr [esi + 0xf8]
00497EC3 fsub qword ptr [0x85b848]
00497EC9 fstp dword ptr [esi + 0xf8]
00497ECF call 0x487ea0
00497ED4 test al, al
00497ED6 je 0x497eff
00497ED8 mov ecx, esi
00497EDA call 0x4636b0
00497EDF mov ecx, esi
00497EE1 call 0x4397f0
00497EE6 fstp dword ptr [esi + 0xf0]
00497EEC mov eax, dword ptr [esi]
00497EEE mov edx, dword ptr [eax + 0xc]
00497EF1 push 3
00497EF3 mov ecx, esi
00497EF5 call edx
00497EF7 pop edi
00497EF8 pop esi
00497EF9 pop ebp
00497EFA pop ebx
00497EFB mov esp, ebp
00497EFD pop ebp
00497EFE ret 
00497EFF cmp dword ptr [esi + 0x764], 0
00497F06 jne 0x497f0f
00497F08 mov byte ptr [esi + 0x7f4], 0
00497F0F mov ecx, esi
00497F11 call 0x438c60
00497F16 test al, al
00497F18 je 0x497f25
00497F1A mov eax, dword ptr [esi]
00497F1C mov edx, dword ptr [eax + 8]
00497F1F push 0
00497F21 mov ecx, esi
00497F23 call edx

; SHOT 400 RANGE 00495B05 0049605A
00495B05 mov ecx, esi
00495B07 fstp st(0)
00495B09 call 0x487ca0
00495B0E cmp word ptr [esi + 0x13e], 0
00495B16 jne 0x495b28
00495B18 cmp dword ptr [esi + 0x760], 0
00495B1F jne 0x495b28
00495B21 mov byte ptr [esi + 0x7f4], 0
00495B28 mov ecx, esi
00495B2A call 0x438c60
00495B2F test al, al
00495B31 je 0x495b3e
00495B33 mov edx, dword ptr [esi]
00495B35 mov eax, dword ptr [edx + 8]
00495B38 push 0
00495B3A mov ecx, esi
00495B3C call eax
00495B3E mov eax, dword ptr [esi + 0x144]
00495B44 test eax, eax
00495B46 jne 0x495bd9
00495B4C cmp word ptr [esi + 0x142], ax
00495B53 jne 0x495bd9
00495B59 cmp word ptr [esi + 0x140], ax
00495B60 jne 0x495bd9
00495B62 cmp word ptr [esi + 0x13e], 1
00495B6A jne 0x495bd9
00495B6C cmp byte ptr [esi + 0x7f4], 1
00495B73 jne 0x495bd9
00495B75 mov edx, dword ptr [esi]
00495B77 mov eax, dword ptr [edx + 0xc]
00495B7A push 4
00495B7C mov ecx, esi
00495B7E call eax
00495B80 fld dword ptr [esi + 0xf0]
00495B86 movzx eax, byte ptr [esi + 0x104]
00495B8D fadd qword ptr [0x85bc18]
00495B93 push 1
00495B95 push eax
00495B96 movsx eax, al
00495B99 fstp dword ptr [esp + 0x1c]
00495B9D fld dword ptr [esp + 0x1c]
00495BA1 mov ecx, eax
00495BA3 shl ecx, 6
00495BA6 sub esp, 8
00495BA9 add ecx, eax
00495BAB mov dword ptr [esp + 0x24], ecx
00495BAF fstp dword ptr [esp + 4]
00495BB3 mov ecx, esi
00495BB5 fild dword ptr [esp + 0x24]
00495BB9 fadd dword ptr [esi + 0xec]
00495BBF fstp dword ptr [esp + 0x24]
00495BC3 fld dword ptr [esp + 0x24]
00495BC7 fstp dword ptr [esp]
00495BCA push 0x3e
00495BCC call 0x438ce0
00495BD1 pop edi
00495BD2 pop esi
00495BD3 pop ebp
00495BD4 pop ebx
00495BD5 mov esp, ebp
00495BD7 pop ebp
00495BD8 ret 
00495BD9 test eax, eax
00495BDB mov edi, 0xffffffe2
00495BE0 lea ebx, [edi + 0x3c]
00495BE3 jne 0x495cb3
00495BE9 cmp word ptr [esi + 0x142], ax
00495BF0 jne 0x495cb3
00495BF6 cmp word ptr [esi + 0x140], ax
00495BFD jne 0x495cb3
00495C03 cmp word ptr [esi + 0x13e], 2
00495C0B jne 0x495cd5
00495C11 fld dword ptr [0x85bc14]
00495C17 sub esp, 8
00495C1A fstp dword ptr [esp + 4]
00495C1E mov ecx, esi
00495C20 fld dword ptr [0x85bc10]
00495C26 fstp dword ptr [esp]
00495C29 call 0x4877c0
00495C2E mov eax, dword ptr [esi + 0x170]
00495C34 movsx edx, byte ptr [esi + 0x104]
00495C3B fld dword ptr [eax + 0xec]
00495C41 fsub dword ptr [esi + 0xec]
00495C47 mov dword ptr [esp + 0x14], edx
00495C4B sub esp, 8
00495C4E fild dword ptr [esp + 0x1c]
00495C52 fmulp st(1)
00495C54 fstp dword ptr [esp + 0x1c]
00495C58 fld dword ptr [esp + 0x1c]
00495C5C fstp dword ptr [esp + 4]
00495C60 fld dword ptr [eax + 0xf0]
00495C66 fsub dword ptr [esi + 0xf0]
00495C6C fstp dword ptr [esp + 0x1c]
00495C70 fld dword ptr [esp + 0x1c]
00495C74 fstp dword ptr [esp]
00495C77 call 0x409760
00495C7C add esp, 8
00495C7F call 0x820230
00495C84 neg ax
00495C87 cmp ax, di
00495C8A mov word ptr [esi + 0x7d4], ax
00495C91 jge 0x495c9a
00495C93 mov word ptr [esi + 0x7d4], di
00495C9A cmp word ptr [esi + 0x7d4], bx
00495CA1 jle 0x495caa
00495CA3 mov word ptr [esi + 0x7d4], bx
00495CAA mov word ptr [esi + 0x7d0], 1
00495CB3 cmp word ptr [esi + 0x13e], 2
00495CBB jne 0x495cd5
00495CBD mov ebp, 0xf
00495CC2 cmp dword ptr [esi + 0x144], ebp
00495CC8 jle 0x495cda
00495CCA mov eax, dword ptr [esi]
00495CCC mov edx, dword ptr [eax + 0x14]
00495CCF mov ecx, esi
00495CD1 call edx
00495CD3 jmp 0x495cda
00495CD5 mov ebp, 0xf
00495CDA cmp dword ptr [esi + 0x144], 0
00495CE1 jne 0x495d0c
00495CE3 cmp word ptr [esi + 0x142], 0
00495CEB jne 0x495d0c
00495CED cmp word ptr [esi + 0x140], 0
00495CF5 jne 0x495d0c
00495CF7 cmp word ptr [esi + 0x13e], 4
00495CFF jne 0x495d27
00495D01 mov eax, dword ptr [esi]
00495D03 mov edx, dword ptr [eax + 8]
00495D06 push 0
00495D08 mov ecx, esi
00495D0A call edx
00495D0C cmp word ptr [esi + 0x13e], 4
00495D14 jne 0x495d27
00495D16 cmp dword ptr [esi + 0x144], ebp
00495D1C jle 0x495d27
00495D1E mov eax, dword ptr [esi]
00495D20 mov edx, dword ptr [eax + 0x14]
00495D23 mov ecx, esi
00495D25 call edx
00495D27 cmp dword ptr [esi + 0x144], 0
00495D2E jne 0x495e00
00495D34 cmp word ptr [esi + 0x142], 0
00495D3C jne 0x495e00
00495D42 cmp word ptr [esi + 0x140], 0
00495D4A jne 0x495e00
00495D50 cmp word ptr [esi + 0x13e], 6
00495D58 jne 0x495e1b
00495D5E fld dword ptr [0x85bc14]
00495D64 sub esp, 8
00495D67 fstp dword ptr [esp + 4]
00495D6B mov ecx, esi
00495D6D fld dword ptr [0x85bc10]
00495D73 fstp dword ptr [esp]
00495D76 call 0x4877c0
00495D7B mov eax, dword ptr [esi + 0x170]
00495D81 movsx ecx, byte ptr [esi + 0x104]
00495D88 fld dword ptr [eax + 0xec]
00495D8E fsub dword ptr [esi + 0xec]
00495D94 mov dword ptr [esp + 0x14], ecx
00495D98 sub esp, 8
00495D9B fild dword ptr [esp + 0x1c]
00495D9F fmulp st(1)
00495DA1 fstp dword ptr [esp + 0x1c]
00495DA5 fld dword ptr [esp + 0x1c]
00495DA9 fstp dword ptr [esp + 4]
00495DAD fld dword ptr [eax + 0xf0]
00495DB3 fsub dword ptr [esi + 0xf0]
00495DB9 fstp dword ptr [esp + 0x1c]
00495DBD fld dword ptr [esp + 0x1c]
00495DC1 fstp dword ptr [esp]
00495DC4 call 0x409760
00495DC9 add esp, 8
00495DCC call 0x820230
00495DD1 neg ax
00495DD4 cmp ax, di
00495DD7 mov word ptr [esi + 0x7d4], ax
00495DDE jge 0x495de7
00495DE0 mov word ptr [esi + 0x7d4], di
00495DE7 cmp word ptr [esi + 0x7d4], bx
00495DEE jle 0x495df7
00495DF0 mov word ptr [esi + 0x7d4], bx
00495DF7 mov word ptr [esi + 0x7d0], 1
00495E00 cmp word ptr [esi + 0x13e], 6
00495E08 jne 0x495e1b
00495E0A cmp dword ptr [esi + 0x144], ebp
00495E10 jle 0x495e1b
00495E12 mov edx, dword ptr [esi]
00495E14 mov eax, dword ptr [edx + 0x14]
00495E17 mov ecx, esi
00495E19 call eax
00495E1B movzx eax, word ptr [esi + 0x7d0]
00495E22 test ax, ax
00495E25 jle 0x4a3dcc
00495E2B movsx eax, ax
00495E2E cdq 
00495E2F mov ecx, 3
00495E34 idiv ecx
00495E36 cmp byte ptr [esi + 0x7f4], 0
00495E3D jne 0x495f18
00495E43 cmp edx, 1
00495E46 jne 0x49604a
00495E4C cmp word ptr [esi + 0x7d2], 5
00495E54 jge 0x49604a
00495E5A mov dword ptr [esi + 0x190], edx
00495E60 cmp word ptr [esi + 0x7d2], 0
00495E68 jne 0x495e78
00495E6A push 0x2d
00495E6C push 0xc8
00495E71 mov ecx, esi
00495E73 call 0x47a9e0
00495E78 movsx eax, word ptr [esi + 0x7d2]
00495E7F sub eax, 2
00495E82 lea edx, [eax + eax*4]
00495E85 mov dword ptr [esp + 0x14], edx
00495E89 push 0xa
00495E8B mov ecx, esi
00495E8D fild dword ptr [esp + 0x18]
00495E91 fadd dword ptr [esi + 0x7f0]
00495E97 fstp dword ptr [esp + 0x598]
00495E9E fld dword ptr [0x85b3b0]
00495EA4 fstp dword ptr [esp + 0x59c]
00495EAB fldz 
00495EAD fstp dword ptr [esp + 0x5a0]
00495EB4 call 0x487870
00495EB9 fld dword ptr [esi + 0xf0]
00495EBF movzx eax, byte ptr [esi + 0x104]
00495EC6 fadd qword ptr [0x85bc08]
00495ECC movsx edx, al
00495ECF push 3
00495ED1 imul edx, edx, 0x72
00495ED4 fstp dword ptr [esp + 0x18]
00495ED8 fld dword ptr [esp + 0x18]
00495EDC lea ecx, [esp + 0x598]
00495EE3 push ecx
00495EE4 push 1
00495EE6 push eax
00495EE7 sub esp, 8
00495EEA mov dword ptr [esp + 0x2c], edx
00495EEE mov ecx, esi
00495EF0 fstp dword ptr [esp + 4]
00495EF4 fild dword ptr [esp + 0x2c]
00495EF8 fadd dword ptr [esi + 0xec]
00495EFE fstp dword ptr [esp + 0x2c]
00495F02 fld dword ptr [esp + 0x2c]
00495F06 fstp dword ptr [esp]
00495F09 push 0x320
00495F0E call 0x46eb30
00495F13 jmp 0x496039
00495F18 cmp edx, 1
00495F1B jne 0x49604a
00495F21 cmp word ptr [esi + 0x7d2], 5
00495F29 jge 0x49604a
00495F2F mov dword ptr [esi + 0x190], edx
00495F35 cmp word ptr [esi + 0x7d2], 0
00495F3D jne 0x495f4d
00495F3F push 0x2d
00495F41 push 0xc8
00495F46 mov ecx, esi
00495F48 call 0x47a9e0
00495F4D movsx eax, word ptr [esi + 0x7d2]
00495F54 sub eax, 2
00495F57 lea edx, [eax + eax*4]
00495F5A mov dword ptr [esp + 0x14], edx
00495F5E push 0xa
00495F60 mov ecx, esi
00495F62 fild dword ptr [esp + 0x18]
00495F66 fadd dword ptr [esi + 0x7f0]
00495F6C fstp dword ptr [esp + 0x324]
00495F73 fld dword ptr [0x85b3b0]
00495F79 fstp dword ptr [esp + 0x328]
00495F80 fldz 
00495F82 fstp dword ptr [esp + 0x32c]
00495F89 call 0x487870
00495F8E lea edi, [esi + 4]
00495F91 mov ebp, 2
00495F96 push ebx
00495F97 push -0x1e
00495F99 mov ecx, edi
00495F9B call 0x438c40
00495FA0 mov dword ptr [esp + 0x14], eax
00495FA4 fild dword ptr [esp + 0x14]
00495FA8 push 5
00495FAA push 0
00495FAC mov ecx, edi
00495FAE fadd dword ptr [esi + 0x7f0]
00495FB4 fstp dword ptr [esp + 0x328]
00495FBB call 0x438c40
00495FC0 mov ecx, 0xf
00495FC5 sub ecx, eax
00495FC7 mov dword ptr [esp + 0x14], ecx
00495FCB fild dword ptr [esp + 0x14]
00495FCF push 3
00495FD1 lea edx, [esp + 0x324]
00495FD8 push edx
00495FD9 fstp dword ptr [esp + 0x32c]
00495FE0 movzx eax, byte ptr [esi + 0x104]
00495FE7 fld dword ptr [esi + 0xf0]
00495FED push 1
00495FEF fadd qword ptr [0x85bc08]
00495FF5 push eax
00495FF6 movsx eax, al
00495FF9 fstp dword ptr [esp + 0x24]
00495FFD fld dword ptr [esp + 0x24]
00496001 imul eax, eax, 0x72
00496004 sub esp, 8
00496007 mov dword ptr [esp + 0x2c], eax
0049600B mov ecx, esi
0049600D fstp dword ptr [esp + 4]
00496011 fild dword ptr [esp + 0x2c]
00496015 fadd dword ptr [esi + 0xec]
0049601B fstp dword ptr [esp + 0x2c]
0049601F fld dword ptr [esp + 0x2c]
00496023 fstp dword ptr [esp]
00496026 push 0x320
0049602B call 0x46eb30
00496030 sub ebp, 1
00496033 jne 0x495f96
00496039 push 0
0049603B mov ecx, esi
0049603D call 0x464980
00496042 add word ptr [esi + 0x7d2], 1
0049604A add word ptr [esi + 0x7d0], 1
00496052 pop edi
00496053 pop esi
00496054 pop ebp
00496055 pop ebx
00496056 mov esp, ebp
00496058 pop ebp
00496059 ret 
; SHOT 401 RANGE 0049605A 004965D7
0049605A mov ecx, esi
0049605C fstp st(0)
0049605E call 0x487ca0
00496063 cmp word ptr [esi + 0x13e], 0
0049606B jne 0x49607d
0049606D cmp dword ptr [esi + 0x760], 0
00496074 jne 0x49607d
00496076 mov byte ptr [esi + 0x7f4], 0
0049607D mov ecx, esi
0049607F call 0x438c60
00496084 test al, al
00496086 je 0x496093
00496088 mov edx, dword ptr [esi]
0049608A mov eax, dword ptr [edx + 8]
0049608D push 0
0049608F mov ecx, esi
00496091 call eax
00496093 mov eax, dword ptr [esi + 0x144]
00496099 test eax, eax
0049609B jne 0x496131
004960A1 cmp word ptr [esi + 0x142], ax
004960A8 jne 0x496131
004960AE cmp word ptr [esi + 0x140], ax
004960B5 jne 0x496131
004960B7 mov ebp, 1
004960BC cmp word ptr [esi + 0x13e], bp
004960C3 jne 0x496136
004960C5 cmp byte ptr [esi + 0x7f4], 1
004960CC jne 0x496136
004960CE mov edx, dword ptr [esi]
004960D0 mov eax, dword ptr [edx + 0xc]
004960D3 push 4
004960D5 mov ecx, esi
004960D7 call eax
004960D9 fld dword ptr [esi + 0xf0]
004960DF movzx eax, byte ptr [esi + 0x104]
004960E6 fadd qword ptr [0x85bc18]
004960EC push ebp
004960ED push eax
004960EE movsx eax, al
004960F1 fstp dword ptr [esp + 0x1c]
004960F5 fld dword ptr [esp + 0x1c]
004960F9 mov ecx, eax
004960FB shl ecx, 6
004960FE sub esp, 8
00496101 add ecx, eax
00496103 mov dword ptr [esp + 0x24], ecx
00496107 fstp dword ptr [esp + 4]
0049610B mov ecx, esi
0049610D fild dword ptr [esp + 0x24]
00496111 fadd dword ptr [esi + 0xec]
00496117 fstp dword ptr [esp + 0x24]
0049611B fld dword ptr [esp + 0x24]
0049611F fstp dword ptr [esp]
00496122 push 0x3e
00496124 call 0x438ce0
00496129 pop edi
0049612A pop esi
0049612B pop ebp
0049612C pop ebx
0049612D mov esp, ebp
0049612F pop ebp
00496130 ret 
00496131 mov ebp, 1
00496136 test eax, eax
00496138 mov edi, 0xffffffd8
0049613D jne 0x49620e
00496143 cmp word ptr [esi + 0x142], ax
0049614A jne 0x49620e
00496150 cmp word ptr [esi + 0x140], ax
00496157 jne 0x49620e
0049615D cmp word ptr [esi + 0x13e], 2
00496165 jne 0x496230
0049616B mov eax, dword ptr [esi + 0x170]
00496171 movsx edx, byte ptr [esi + 0x104]
00496178 fld dword ptr [eax + 0xec]
0049617E fsub dword ptr [esi + 0xec]
00496184 mov dword ptr [esp + 0x14], edx
00496188 sub esp, 8
0049618B fild dword ptr [esp + 0x1c]
0049618F fmulp st(1)
00496191 fstp dword ptr [esp + 0x1c]
00496195 fld dword ptr [esp + 0x1c]
00496199 fstp dword ptr [esp + 4]
0049619D fld dword ptr [eax + 0xf0]
004961A3 fsub dword ptr [esi + 0xf0]
004961A9 fstp dword ptr [esp + 0x1c]
004961AD fld dword ptr [esp + 0x1c]
004961B1 fstp dword ptr [esp]
004961B4 call 0x409760
004961B9 add esp, 8
004961BC call 0x820230
004961C1 neg ax
004961C4 cmp ax, 0xffc4
004961C8 mov word ptr [esi + 0x7d4], ax
004961CF jge 0x4961da
004961D1 mov word ptr [esi + 0x7d4], 0xffc4
004961DA cmp word ptr [esi + 0x7d4], di
004961E1 jle 0x4961ea
004961E3 mov word ptr [esi + 0x7d4], di
004961EA fld dword ptr [0x85bc00]
004961F0 sub esp, 8
004961F3 fstp dword ptr [esp + 4]
004961F7 mov ecx, esi
004961F9 fld dword ptr [0x85bc14]
004961FF fstp dword ptr [esp]
00496202 call 0x4877c0
00496207 mov word ptr [esi + 0x7d0], bp
0049620E cmp word ptr [esi + 0x13e], 2
00496216 jne 0x496230
00496218 mov ebx, 0xf
0049621D cmp dword ptr [esi + 0x144], ebx
00496223 jle 0x496235
00496225 mov eax, dword ptr [esi]
00496227 mov edx, dword ptr [eax + 0x14]
0049622A mov ecx, esi
0049622C call edx
0049622E jmp 0x496235
00496230 mov ebx, 0xf
00496235 cmp dword ptr [esi + 0x144], 0
0049623C jne 0x496267
0049623E cmp word ptr [esi + 0x142], 0
00496246 jne 0x496267
00496248 cmp word ptr [esi + 0x140], 0
00496250 jne 0x496267
00496252 cmp word ptr [esi + 0x13e], 4
0049625A jne 0x496282
0049625C mov eax, dword ptr [esi]
0049625E mov edx, dword ptr [eax + 8]
00496261 push 0
00496263 mov ecx, esi
00496265 call edx
00496267 cmp word ptr [esi + 0x13e], 4
0049626F jne 0x496282
00496271 cmp dword ptr [esi + 0x144], ebx
00496277 jle 0x496282
00496279 mov eax, dword ptr [esi]
0049627B mov edx, dword ptr [eax + 0x14]
0049627E mov ecx, esi
00496280 call edx
00496282 cmp dword ptr [esi + 0x144], 0
00496289 jne 0x49635c
0049628F cmp word ptr [esi + 0x142], 0
00496297 jne 0x49635c
0049629D cmp word ptr [esi + 0x140], 0
004962A5 jne 0x49635c
004962AB cmp word ptr [esi + 0x13e], 6
004962B3 jne 0x496377
004962B9 mov eax, dword ptr [esi + 0x170]
004962BF movsx ecx, byte ptr [esi + 0x104]
004962C6 fld dword ptr [eax + 0xec]
004962CC fsub dword ptr [esi + 0xec]
004962D2 mov dword ptr [esp + 0x14], ecx
004962D6 sub esp, 8
004962D9 fild dword ptr [esp + 0x1c]
004962DD fmulp st(1)
004962DF fstp dword ptr [esp + 0x1c]
004962E3 fld dword ptr [esp + 0x1c]
004962E7 fstp dword ptr [esp + 4]
004962EB fld dword ptr [eax + 0xf0]
004962F1 fsub dword ptr [esi + 0xf0]
004962F7 fstp dword ptr [esp + 0x1c]
004962FB fld dword ptr [esp + 0x1c]
004962FF fstp dword ptr [esp]
00496302 call 0x409760
00496307 add esp, 8
0049630A call 0x820230
0049630F neg ax
00496312 cmp ax, 0xffc4
00496316 mov word ptr [esi + 0x7d4], ax
0049631D jge 0x496328
0049631F mov word ptr [esi + 0x7d4], 0xffc4
00496328 cmp word ptr [esi + 0x7d4], di
0049632F jle 0x496338
00496331 mov word ptr [esi + 0x7d4], di
00496338 fld dword ptr [0x85bc00]
0049633E sub esp, 8
00496341 fstp dword ptr [esp + 4]
00496345 mov ecx, esi
00496347 fld dword ptr [0x85bc14]
0049634D fstp dword ptr [esp]
00496350 call 0x4877c0
00496355 mov word ptr [esi + 0x7d0], bp
0049635C cmp word ptr [esi + 0x13e], 6
00496364 jne 0x496377
00496366 cmp dword ptr [esi + 0x144], ebx
0049636C jle 0x496377
0049636E mov edx, dword ptr [esi]
00496370 mov eax, dword ptr [edx + 0x14]
00496373 mov ecx, esi
00496375 call eax
00496377 movzx eax, word ptr [esi + 0x7d0]
0049637E test ax, ax
00496381 jle 0x4a3dcc
00496387 movsx eax, ax
0049638A cdq 
0049638B mov ecx, 3
00496390 idiv ecx
00496392 cmp byte ptr [esi + 0x7f4], 0
00496399 jne 0x49648c
0049639F cmp edx, ebp
004963A1 jne 0x4965c8
004963A7 cmp word ptr [esi + 0x7d2], 5
004963AF jge 0x4965c8
004963B5 mov dword ptr [esi + 0x190], ebp
004963BB cmp word ptr [esi + 0x7d2], 0
004963C3 jne 0x4963d3
004963C5 push 0x2d
004963C7 push 0xc8
004963CC mov ecx, esi
004963CE call 0x47a9e0
004963D3 push 0xa
004963D5 mov ecx, esi
004963D7 call 0x487870
004963DC movsx eax, word ptr [esi + 0x7d2]
004963E3 sub eax, 2
004963E6 lea edx, [eax + eax*4]
004963E9 mov dword ptr [esp + 0x14], edx
004963ED push 3
004963EF lea ecx, [esp + 0x544]
004963F6 fild dword ptr [esp + 0x18]
004963FA push ecx
004963FB push ebp
004963FC mov ecx, esi
004963FE fadd dword ptr [esi + 0x7f0]
00496404 fstp dword ptr [esp + 0x54c]
0049640B fld dword ptr [0x85b3b0]
00496411 fstp dword ptr [esp + 0x550]
00496418 fldz 
0049641A fstp dword ptr [esp + 0x554]
00496421 movzx eax, byte ptr [esi + 0x104]
00496428 fld dword ptr [esi + 0xf0]
0049642E fadd qword ptr [0x85bbf8]
00496434 movsx edx, al
00496437 imul edx, edx, 0x5a
0049643A fstp dword ptr [esp + 0x20]
0049643E fld dword ptr [esp + 0x20]
00496442 push eax
00496443 sub esp, 8
00496446 mov dword ptr [esp + 0x2c], edx
0049644A fstp dword ptr [esp + 4]
0049644E fild dword ptr [esp + 0x2c]
00496452 fadd dword ptr [esi + 0xec]
00496458 fstp dword ptr [esp + 0x2c]
0049645C fld dword ptr [esp + 0x2c]
00496460 fstp dword ptr [esp]
00496463 push 0x320
00496468 call 0x46eb30
0049646D push 0
0049646F mov ecx, esi
00496471 call 0x464980
00496476 add word ptr [esi + 0x7d2], bp
0049647D add word ptr [esi + 0x7d0], bp
00496484 pop edi
00496485 pop esi
00496486 pop ebp
00496487 pop ebx
00496488 mov esp, ebp
0049648A pop ebp
0049648B ret 
0049648C cmp edx, ebp
0049648E jne 0x4965c8
00496494 cmp word ptr [esi + 0x7d2], 5
0049649C jge 0x4965c8
004964A2 mov dword ptr [esi + 0x190], ebp
004964A8 cmp word ptr [esi + 0x7d2], 0
004964B0 jne 0x4964c0
004964B2 push 0x2d
004964B4 push 0xc8
004964B9 mov ecx, esi
004964BB call 0x47a9e0
004964C0 push 0xa
004964C2 mov ecx, esi
004964C4 call 0x487870
004964C9 movsx eax, word ptr [esi + 0x7d2]
004964D0 sub eax, 2
004964D3 lea edx, [eax + eax*4]
004964D6 mov dword ptr [esp + 0x14], edx
004964DA lea edi, [esi + 4]
004964DD mov ebp, 2
004964E2 fild dword ptr [esp + 0x14]
004964E6 mov ebx, 0x1e
004964EB fadd dword ptr [esi + 0x7f0]
004964F1 fstp dword ptr [esp + 0x2a0]
004964F8 fld dword ptr [0x85b3b0]
004964FE fstp dword ptr [esp + 0x2a4]
00496505 fldz 
00496507 fstp dword ptr [esp + 0x2a8]
0049650E mov edi, edi
00496510 push ebx
00496511 push -0x1e
00496513 mov ecx, edi
00496515 call 0x438c40
0049651A mov dword ptr [esp + 0x14], eax
0049651E fild dword ptr [esp + 0x14]
00496522 push 5
00496524 push 0
00496526 mov ecx, edi
00496528 fadd dword ptr [esi + 0x7f0]
0049652E fstp dword ptr [esp + 0x2a8]
00496535 call 0x438c40
0049653A mov ecx, 0xf
0049653F sub ecx, eax
00496541 mov dword ptr [esp + 0x14], ecx
00496545 fild dword ptr [esp + 0x14]
00496549 push 3
0049654B lea edx, [esp + 0x2a4]
00496552 push edx
00496553 fstp dword ptr [esp + 0x2ac]
0049655A movzx eax, byte ptr [esi + 0x104]
00496561 fld dword ptr [esi + 0xf0]
00496567 push 1
00496569 fadd qword ptr [0x85bbf8]
0049656F push eax
00496570 movsx eax, al
00496573 fstp dword ptr [esp + 0x24]
00496577 fld dword ptr [esp + 0x24]
0049657B imul eax, eax, 0x5a
0049657E sub esp, 8
00496581 mov dword ptr [esp + 0x2c], eax
00496585 mov ecx, esi
00496587 fstp dword ptr [esp + 4]
0049658B fild dword ptr [esp + 0x2c]
0049658F fadd dword ptr [esi + 0xec]
00496595 fstp dword ptr [esp + 0x2c]
00496599 fld dword ptr [esp + 0x2c]
0049659D fstp dword ptr [esp]
004965A0 push 0x320
004965A5 call 0x46eb30
004965AA sub ebp, 1
004965AD jne 0x496510
004965B3 push ebp
004965B4 mov ecx, esi
004965B6 call 0x464980
004965BB add word ptr [esi + 0x7d2], 1
004965C3 mov ebp, 1
004965C8 add word ptr [esi + 0x7d0], bp
004965CF pop edi
004965D0 pop esi
004965D1 pop ebp
004965D2 pop ebx
004965D3 mov esp, ebp
004965D5 pop ebp
004965D6 ret 
; SHOT 402 RANGE 004965D7 004967B5
004965D7 mov ecx, esi
004965D9 fstp st(0)
004965DB call 0x487ca0
004965E0 movzx eax, word ptr [esi + 0x7d0]
004965E7 test ax, ax
004965EA jle 0x496626
004965EC add eax, 1
004965EF mov word ptr [esi + 0x7d0], ax
004965F6 cmp word ptr [esi + 0x7d8], 0
004965FE je 0x496626
00496600 movsx eax, ax
00496603 cdq 
00496604 mov ecx, 3
00496609 idiv ecx
0049660B cmp edx, 1
0049660E jne 0x496626
00496610 movzx eax, word ptr [esi + 0x7d2]
00496617 cmp ax, 5
0049661B jge 0x496626
0049661D add eax, edx
0049661F mov word ptr [esi + 0x7d2], ax
00496626 mov edi, 2
0049662B cmp word ptr [esi + 0x13e], di
00496632 jne 0x496641
00496634 cmp dword ptr [esi + 0x144], 0xa
0049663B jg 0x4957c4
00496641 mov ecx, esi
00496643 call 0x438c60
00496648 test al, al
0049664A je 0x496656
0049664C mov edx, dword ptr [esi]
0049664E mov eax, dword ptr [edx + 8]
00496651 push edi
00496652 mov ecx, esi
00496654 call eax
00496656 cmp dword ptr [esi + 0x144], 0
0049665D jne 0x4a3dcc
00496663 cmp word ptr [esi + 0x142], 0
0049666B jne 0x49676c
00496671 cmp word ptr [esi + 0x140], 0
00496679 jne 0x49676c
0049667F cmp word ptr [esi + 0x13e], di
00496686 jne 0x49676c
0049668C push 0x1e
0049668E mov ecx, esi
00496690 mov dword ptr [esi + 0x190], 1
0049669A call 0x487870
0049669F fldz 
004966A1 fst dword ptr [esp + 0x314]
004966A8 push 3
004966AA fst dword ptr [esp + 0x31c]
004966B1 lea ecx, [esp + 0x318]
004966B8 fstp dword ptr [esp + 0x320]
004966BF push ecx
004966C0 movzx eax, byte ptr [esi + 0x104]
004966C7 fld dword ptr [esi + 0xf0]
004966CD movsx edx, al
004966D0 imul edx, edx, 0x5e
004966D3 push ebp
004966D4 push eax
004966D5 sub esp, 8
004966D8 mov dword ptr [esp + 0x2c], edx
004966DC mov ecx, esi
004966DE fstp dword ptr [esp + 4]
004966E2 fild dword ptr [esp + 0x2c]
004966E6 fadd dword ptr [esi + 0xec]
004966EC fstp dword ptr [esp + 0x2c]
004966F0 fld dword ptr [esp + 0x2c]
004966F4 fstp dword ptr [esp]
004966F7 push 0x327
004966FC call 0x46eb30
00496701 fld1 
00496703 fstp dword ptr [esp + 0x31c]
0049670A push 3
0049670C movzx eax, byte ptr [esi + 0x104]
00496713 fld dword ptr [esi + 0xf0]
00496719 movsx edx, al
0049671C imul edx, edx, 0x5e
0049671F lea ecx, [esp + 0x318]
00496726 push ecx
00496727 push ebp
00496728 push eax
00496729 sub esp, 8
0049672C mov dword ptr [esp + 0x2c], edx
00496730 mov ecx, esi
00496732 fstp dword ptr [esp + 4]
00496736 fild dword ptr [esp + 0x2c]
0049673A fadd dword ptr [esi + 0xec]
00496740 fstp dword ptr [esp + 0x2c]
00496744 fld dword ptr [esp + 0x2c]
00496748 fstp dword ptr [esp]
0049674B push 0x327
00496750 call 0x46eb30
00496755 push 1
00496757 mov ecx, esi
00496759 call 0x464980
0049675E push 0x2d
00496760 push 0xc8
00496765 mov ecx, esi
00496767 call 0x47a9e0
0049676C cmp dword ptr [esi + 0x144], 0
00496773 jne 0x4a3dcc
00496779 cmp word ptr [esi + 0x142], 0
00496781 jne 0x4a3dcc
00496787 cmp word ptr [esi + 0x140], 0
0049678F jne 0x4a3dcc
00496795 cmp word ptr [esi + 0x13e], 4
0049679D jne 0x4a3dcc
004967A3 mov eax, dword ptr [esi]
004967A5 mov edx, dword ptr [eax + 8]
004967A8 push edi
004967A9 mov ecx, esi
004967AB call edx
004967AD pop edi
004967AE pop esi
004967AF pop ebp
004967B0 pop ebx
004967B1 mov esp, ebp
004967B3 pop ebp
004967B4 ret 
; SHOT 404 RANGE 004967B5 00496DB0
004967B5 mov ebp, 8
004967BA fstp st(0)
004967BC cmp word ptr [esi + 0x13e], bp
004967C3 jne 0x4967cc
004967C5 mov ecx, esi
004967C7 call 0x487ca0
004967CC fld dword ptr [esi + 0xf8]
004967D2 mov ecx, esi
004967D4 fsub dword ptr [esi + 0x100]
004967DA fstp dword ptr [esi + 0xf8]
004967E0 call 0x487ea0
004967E5 test al, al
004967E7 je 0x496828
004967E9 cmp word ptr [esi + 0x13e], bp
004967F0 jge 0x496828
004967F2 mov eax, dword ptr [esi]
004967F4 mov edx, dword ptr [eax + 0xc]
004967F7 push ebp
004967F8 mov ecx, esi
004967FA call edx
004967FC mov ecx, esi
004967FE mov byte ptr [esi + 0x49b], 0
00496805 call 0x4397f0
0049680A fstp dword ptr [esi + 0xf0]
00496810 mov ecx, esi
00496812 call 0x4636b0
00496817 mov word ptr [esi + 0x7d0], 0
00496820 pop edi
00496821 pop esi
00496822 pop ebp
00496823 pop ebx
00496824 mov esp, ebp
00496826 pop ebp
00496827 ret 
00496828 cmp word ptr [esi + 0x13e], 0
00496830 jne 0x496842
00496832 cmp dword ptr [esi + 0x760], 0
00496839 jne 0x496842
0049683B mov byte ptr [esi + 0x7f4], 0
00496842 mov ecx, esi
00496844 call 0x438c60
00496849 test al, al
0049684B je 0x496858
0049684D mov eax, dword ptr [esi]
0049684F mov edx, dword ptr [eax + 8]
00496852 push 0
00496854 mov ecx, esi
00496856 call edx
00496858 mov eax, dword ptr [esi + 0x144]
0049685E test eax, eax
00496860 jne 0x4968ef
00496866 cmp word ptr [esi + 0x142], ax
0049686D jne 0x4968ef
00496873 cmp word ptr [esi + 0x140], ax
0049687A jne 0x4968ef
0049687C cmp word ptr [esi + 0x13e], 1
00496884 jne 0x4968ef
00496886 cmp byte ptr [esi + 0x7f4], 1
0049688D jne 0x4968ef
0049688F mov eax, dword ptr [esi]
00496891 mov edx, dword ptr [eax + 0xc]
00496894 push 4
00496896 mov ecx, esi
00496898 call edx
0049689A fld dword ptr [esi + 0xf0]
004968A0 movzx eax, byte ptr [esi + 0x104]
004968A7 fadd qword ptr [0x85bbf0]
004968AD push 1
004968AF push eax
004968B0 movsx eax, al
004968B3 fstp dword ptr [esp + 0x1c]
004968B7 fld dword ptr [esp + 0x1c]
004968BB imul eax, eax, 0x23
004968BE sub esp, 8
004968C1 mov dword ptr [esp + 0x24], eax
004968C5 mov ecx, esi
004968C7 fstp dword ptr [esp + 4]
004968CB fld dword ptr [esi + 0xec]
004968D1 fisub dword ptr [esp + 0x24]
004968D5 fstp dword ptr [esp + 0x24]
004968D9 fld dword ptr [esp + 0x24]
004968DD fstp dword ptr [esp]
004968E0 push 0x3e
004968E2 call 0x438ce0
004968E7 pop edi
004968E8 pop esi
004968E9 pop ebp
004968EA pop ebx
004968EB mov esp, ebp
004968ED pop ebp
004968EE ret 
004968EF test eax, eax
004968F1 mov edi, 0xffffffe2
004968F6 lea ebx, [edi + 0x3c]
004968F9 jne 0x4969c9
004968FF cmp word ptr [esi + 0x142], ax
00496906 jne 0x4969c9
0049690C cmp word ptr [esi + 0x140], ax
00496913 jne 0x4969c9
00496919 cmp word ptr [esi + 0x13e], 2
00496921 jne 0x4969f1
00496927 fld dword ptr [0x85bc14]
0049692D sub esp, 8
00496930 fstp dword ptr [esp + 4]
00496934 mov ecx, esi
00496936 fld dword ptr [0x85bc10]
0049693C fstp dword ptr [esp]
0049693F call 0x4877c0
00496944 mov eax, dword ptr [esi + 0x170]
0049694A movsx ecx, byte ptr [esi + 0x104]
00496951 fld dword ptr [eax + 0xec]
00496957 fsub dword ptr [esi + 0xec]
0049695D mov dword ptr [esp + 0x14], ecx
00496961 sub esp, 8
00496964 fild dword ptr [esp + 0x1c]
00496968 fmulp st(1)
0049696A fstp dword ptr [esp + 0x1c]
0049696E fld dword ptr [esp + 0x1c]
00496972 fstp dword ptr [esp + 4]
00496976 fld dword ptr [eax + 0xf0]
0049697C fsub dword ptr [esi + 0xf0]
00496982 fstp dword ptr [esp + 0x1c]
00496986 fld dword ptr [esp + 0x1c]
0049698A fstp dword ptr [esp]
0049698D call 0x409760
00496992 add esp, 8
00496995 call 0x820230
0049699A neg ax
0049699D cmp ax, di
004969A0 mov word ptr [esi + 0x7d4], ax
004969A7 jge 0x4969b0
004969A9 mov word ptr [esi + 0x7d4], di
004969B0 cmp word ptr [esi + 0x7d4], bx
004969B7 jle 0x4969c0
004969B9 mov word ptr [esi + 0x7d4], bx
004969C0 mov word ptr [esi + 0x7d0], 1
004969C9 cmp word ptr [esi + 0x13e], 2
004969D1 jne 0x4969f1
004969D3 cmp dword ptr [esi + 0x144], 0x14
004969DA jle 0x4969f1
004969DC mov edx, dword ptr [esi]
004969DE mov eax, dword ptr [edx + 0x14]
004969E1 mov ecx, esi
004969E3 call eax
004969E5 fld dword ptr [0x85bc68]
004969EB fstp dword ptr [esi + 0x100]
004969F1 cmp dword ptr [esi + 0x144], 0
004969F8 jne 0x496a23
004969FA cmp word ptr [esi + 0x142], 0
00496A02 jne 0x496a23
00496A04 cmp word ptr [esi + 0x140], 0
00496A0C jne 0x496a23
00496A0E cmp word ptr [esi + 0x13e], 4
00496A16 jne 0x496a3f
00496A18 mov edx, dword ptr [esi]
00496A1A mov eax, dword ptr [edx + 8]
00496A1D push 9
00496A1F mov ecx, esi
00496A21 call eax
00496A23 cmp word ptr [esi + 0x13e], 4
00496A2B jne 0x496a3f
00496A2D cmp dword ptr [esi + 0x144], 0xf
00496A34 jle 0x496a3f
00496A36 mov edx, dword ptr [esi]
00496A38 mov eax, dword ptr [edx + 0x14]
00496A3B mov ecx, esi
00496A3D call eax
00496A3F cmp dword ptr [esi + 0x144], 0
00496A46 jne 0x496b18
00496A4C cmp word ptr [esi + 0x142], 0
00496A54 jne 0x496b18
00496A5A cmp word ptr [esi + 0x140], 0
00496A62 jne 0x496b18
00496A68 cmp word ptr [esi + 0x13e], 6
00496A70 jne 0x496b40
00496A76 fld dword ptr [0x85bc14]
00496A7C sub esp, 8
00496A7F fstp dword ptr [esp + 4]
00496A83 mov ecx, esi
00496A85 fld dword ptr [0x85bc10]
00496A8B fstp dword ptr [esp]
00496A8E call 0x4877c0
00496A93 mov eax, dword ptr [esi + 0x170]
00496A99 movsx ecx, byte ptr [esi + 0x104]
00496AA0 fld dword ptr [eax + 0xec]
00496AA6 fsub dword ptr [esi + 0xec]
00496AAC mov dword ptr [esp + 0x14], ecx
00496AB0 sub esp, 8
00496AB3 fild dword ptr [esp + 0x1c]
00496AB7 fmulp st(1)
00496AB9 fstp dword ptr [esp + 0x1c]
00496ABD fld dword ptr [esp + 0x1c]
00496AC1 fstp dword ptr [esp + 4]
00496AC5 fld dword ptr [eax + 0xf0]
00496ACB fsub dword ptr [esi + 0xf0]
00496AD1 fstp dword ptr [esp + 0x1c]
00496AD5 fld dword ptr [esp + 0x1c]
00496AD9 fstp dword ptr [esp]
00496ADC call 0x409760
00496AE1 add esp, 8
00496AE4 call 0x820230
00496AE9 neg ax
00496AEC cmp ax, di
00496AEF mov word ptr [esi + 0x7d4], ax
00496AF6 jge 0x496aff
00496AF8 mov word ptr [esi + 0x7d4], di
00496AFF cmp word ptr [esi + 0x7d4], bx
00496B06 jle 0x496b0f
00496B08 mov word ptr [esi + 0x7d4], bx
00496B0F mov word ptr [esi + 0x7d0], 1
00496B18 cmp word ptr [esi + 0x13e], 6
00496B20 jne 0x496b40
00496B22 cmp dword ptr [esi + 0x144], 0x14
00496B29 jle 0x496b40
00496B2B mov edx, dword ptr [esi]
00496B2D mov eax, dword ptr [edx + 0x14]
00496B30 mov ecx, esi
00496B32 call eax
00496B34 fld dword ptr [0x85bc68]
00496B3A fstp dword ptr [esi + 0x100]
00496B40 cmp dword ptr [esi + 0x144], 0
00496B47 jne 0x496b71
00496B49 cmp word ptr [esi + 0x142], 0
00496B51 jne 0x496b71
00496B53 cmp word ptr [esi + 0x140], 0
00496B5B jne 0x496b71
00496B5D cmp word ptr [esi + 0x13e], bp
00496B64 jne 0x496b71
00496B66 mov edx, dword ptr [esi]
00496B68 mov eax, dword ptr [edx + 8]
00496B6B push 9
00496B6D mov ecx, esi
00496B6F call eax
00496B71 movzx eax, word ptr [esi + 0x7d0]
00496B78 test ax, ax
00496B7B jle 0x4a3dcc
00496B81 movsx eax, ax
00496B84 cdq 
00496B85 mov ecx, 3
00496B8A idiv ecx
00496B8C cmp byte ptr [esi + 0x7f4], 0
00496B93 jne 0x496c8a
00496B99 cmp edx, 1
00496B9C jne 0x49604a
00496BA2 cmp word ptr [esi + 0x7d2], 5
00496BAA jge 0x49604a
00496BB0 mov edi, edx
00496BB2 push 0xa
00496BB4 mov ecx, esi
00496BB6 mov dword ptr [esi + 0x190], edi
00496BBC call 0x487870
00496BC1 cmp word ptr [esi + 0x7d2], 0
00496BC9 jne 0x496bd9
00496BCB push 0x2d
00496BCD push 0xc8
00496BD2 mov ecx, esi
00496BD4 call 0x47a9e0
00496BD9 movsx eax, word ptr [esi + 0x7d2]
00496BE0 sub eax, 2
00496BE3 lea edx, [eax + eax*4]
00496BE6 mov dword ptr [esp + 0x14], edx
00496BEA push 3
00496BEC lea ecx, [esp + 0x3dc]
00496BF3 fild dword ptr [esp + 0x18]
00496BF7 push ecx
00496BF8 push edi
00496BF9 fadd dword ptr [esi + 0x7f0]
00496BFF fstp dword ptr [esp + 0x3e4]
00496C06 fld dword ptr [0x85b3b0]
00496C0C fstp dword ptr [esp + 0x3e8]
00496C13 fldz 
00496C15 fstp dword ptr [esp + 0x3ec]
00496C1C movzx eax, byte ptr [esi + 0x104]
00496C23 fld dword ptr [esi + 0xf0]
00496C29 fadd qword ptr [0x85bbe8]
00496C2F movsx edx, al
00496C32 push eax
00496C33 sub esp, 8
00496C36 imul edx, edx, 0x53
00496C39 fstp dword ptr [esp + 0x2c]
00496C3D fld dword ptr [esp + 0x2c]
00496C41 fstp dword ptr [esp + 4]
00496C45 mov dword ptr [esp + 0x2c], edx
00496C49 fild dword ptr [esp + 0x2c]
00496C4D fadd dword ptr [esi + 0xec]
00496C53 fstp dword ptr [esp + 0x2c]
00496C57 fld dword ptr [esp + 0x2c]
00496C5B fstp dword ptr [esp]
00496C5E push 0x320
00496C63 mov ecx, esi
00496C65 call 0x46eb30
00496C6A push 0
00496C6C mov ecx, esi
00496C6E call 0x464980
00496C73 add word ptr [esi + 0x7d2], di
00496C7A add word ptr [esi + 0x7d0], 1
00496C82 pop edi
00496C83 pop esi
00496C84 pop ebp
00496C85 pop ebx
00496C86 mov esp, ebp
00496C88 pop ebp
00496C89 ret 
00496C8A cmp edx, 1
00496C8D jne 0x49604a
00496C93 cmp word ptr [esi + 0x7d2], 5
00496C9B jge 0x49604a
00496CA1 push 0xa
00496CA3 mov ecx, esi
00496CA5 mov dword ptr [esi + 0x190], edx
00496CAB call 0x487870
00496CB0 cmp word ptr [esi + 0x7d2], 0
00496CB8 jne 0x496cc8
00496CBA push 0x2d
00496CBC push 0xc8
00496CC1 mov ecx, esi
00496CC3 call 0x47a9e0
00496CC8 movsx eax, word ptr [esi + 0x7d2]
00496CCF sub eax, 2
00496CD2 lea edx, [eax + eax*4]
00496CD5 mov dword ptr [esp + 0x14], edx
00496CD9 lea edi, [esi + 4]
00496CDC mov ebp, 2
00496CE1 fild dword ptr [esp + 0x14]
00496CE5 fadd dword ptr [esi + 0x7f0]
00496CEB fstp dword ptr [esp + 0x2d4]
00496CF2 fld dword ptr [0x85b3b0]
00496CF8 fstp dword ptr [esp + 0x2d8]
00496CFF fldz 
00496D01 fstp dword ptr [esp + 0x2dc]
00496D08 push ebx
00496D09 push -0x1e
00496D0B mov ecx, edi
00496D0D call 0x438c40
00496D12 mov dword ptr [esp + 0x14], eax
00496D16 fild dword ptr [esp + 0x14]
00496D1A push 5
00496D1C push 0
00496D1E mov ecx, edi
00496D20 fadd dword ptr [esi + 0x7f0]
00496D26 fstp dword ptr [esp + 0x2dc]
00496D2D call 0x438c40
00496D32 mov ecx, 0xf
00496D37 sub ecx, eax
00496D39 mov dword ptr [esp + 0x14], ecx
00496D3D fild dword ptr [esp + 0x14]
00496D41 push 3
00496D43 lea edx, [esp + 0x2d8]
00496D4A push edx
00496D4B fstp dword ptr [esp + 0x2e0]
00496D52 movzx eax, byte ptr [esi + 0x104]
00496D59 fld dword ptr [esi + 0xf0]
00496D5F push 1
00496D61 fadd qword ptr [0x85bbe8]
00496D67 push eax
00496D68 movsx eax, al
00496D6B fstp dword ptr [esp + 0x24]
00496D6F fld dword ptr [esp + 0x24]
00496D73 imul eax, eax, 0x53
00496D76 sub esp, 8
00496D79 mov dword ptr [esp + 0x2c], eax
00496D7D mov ecx, esi
00496D7F fstp dword ptr [esp + 4]
00496D83 fild dword ptr [esp + 0x2c]
00496D87 fadd dword ptr [esi + 0xec]
00496D8D fstp dword ptr [esp + 0x2c]
00496D91 fld dword ptr [esp + 0x2c]
00496D95 fstp dword ptr [esp]
00496D98 push 0x320
00496D9D call 0x46eb30
00496DA2 sub ebp, 1
00496DA5 jne 0x496d08
00496DAB jmp 0x496039
; SHOT 406 RANGE 00496DB0 0049738E
00496DB0 mov ebx, 8
00496DB5 fstp st(0)
00496DB7 cmp word ptr [esi + 0x13e], bx
00496DBE jne 0x496dc7
00496DC0 mov ecx, esi
00496DC2 call 0x487ca0
00496DC7 fld dword ptr [esi + 0xf8]
00496DCD mov ecx, esi
00496DCF fsub dword ptr [esi + 0x100]
00496DD5 fstp dword ptr [esi + 0xf8]
00496DDB call 0x487ea0
00496DE0 test al, al
00496DE2 je 0x496e23
00496DE4 cmp word ptr [esi + 0x13e], bx
00496DEB jge 0x496e23
00496DED mov edx, dword ptr [esi]
00496DEF mov eax, dword ptr [edx + 0xc]
00496DF2 push ebx
00496DF3 mov ecx, esi
00496DF5 call eax
00496DF7 mov ecx, esi
00496DF9 mov byte ptr [esi + 0x49b], 0
00496E00 call 0x4397f0
00496E05 fstp dword ptr [esi + 0xf0]
00496E0B mov ecx, esi
00496E0D call 0x4636b0
00496E12 mov word ptr [esi + 0x7d0], 0
00496E1B pop edi
00496E1C pop esi
00496E1D pop ebp
00496E1E pop ebx
00496E1F mov esp, ebp
00496E21 pop ebp
00496E22 ret 
00496E23 cmp word ptr [esi + 0x13e], 0
00496E2B jne 0x496e3d
00496E2D cmp dword ptr [esi + 0x760], 0
00496E34 jne 0x496e3d
00496E36 mov byte ptr [esi + 0x7f4], 0
00496E3D mov ecx, esi
00496E3F call 0x438c60
00496E44 test al, al
00496E46 je 0x496e53
00496E48 mov edx, dword ptr [esi]
00496E4A mov eax, dword ptr [edx + 8]
00496E4D push 0
00496E4F mov ecx, esi
00496E51 call eax
00496E53 mov eax, dword ptr [esi + 0x144]
00496E59 test eax, eax
00496E5B jne 0x496eea
00496E61 cmp word ptr [esi + 0x142], ax
00496E68 jne 0x496eea
00496E6E cmp word ptr [esi + 0x140], ax
00496E75 jne 0x496eea
00496E77 cmp word ptr [esi + 0x13e], 1
00496E7F jne 0x496eea
00496E81 cmp byte ptr [esi + 0x7f4], 1
00496E88 jne 0x496eea
00496E8A movzx eax, byte ptr [esi + 0x104]
00496E91 fld dword ptr [esi + 0xf0]
00496E97 fadd qword ptr [0x85bbf0]
00496E9D movsx ecx, al
00496EA0 imul ecx, ecx, 0x23
00496EA3 fstp dword ptr [esp + 0x14]
00496EA7 fld dword ptr [esp + 0x14]
00496EAB push 1
00496EAD push eax
00496EAE sub esp, 8
00496EB1 mov dword ptr [esp + 0x24], ecx
00496EB5 mov ecx, esi
00496EB7 fstp dword ptr [esp + 4]
00496EBB fld dword ptr [esi + 0xec]
00496EC1 fisub dword ptr [esp + 0x24]
00496EC5 fstp dword ptr [esp + 0x24]
00496EC9 fld dword ptr [esp + 0x24]
00496ECD fstp dword ptr [esp]
00496ED0 push 0x3e
00496ED2 call 0x438ce0
00496ED7 mov edx, dword ptr [esi]
00496ED9 mov eax, dword ptr [edx + 0xc]
00496EDC push 4
00496EDE mov ecx, esi
00496EE0 call eax
00496EE2 pop edi
00496EE3 pop esi
00496EE4 pop ebp
00496EE5 pop ebx
00496EE6 mov esp, ebp
00496EE8 pop ebp
00496EE9 ret 
00496EEA test eax, eax
00496EEC mov ebp, 0x3c
00496EF1 lea edi, [ebp - 0x14]
00496EF4 jne 0x496fc4
00496EFA cmp word ptr [esi + 0x142], ax
00496F01 jne 0x496fc4
00496F07 cmp word ptr [esi + 0x140], ax
00496F0E jne 0x496fc4
00496F14 cmp word ptr [esi + 0x13e], 2
00496F1C jne 0x496fc4
00496F22 fld dword ptr [0x85bbe4]
00496F28 sub esp, 8
00496F2B fstp dword ptr [esp + 4]
00496F2F mov ecx, esi
00496F31 fld dword ptr [0x85bbe0]
00496F37 fstp dword ptr [esp]
00496F3A call 0x4877c0
00496F3F mov eax, dword ptr [esi + 0x170]
00496F45 movsx ecx, byte ptr [esi + 0x104]
00496F4C fld dword ptr [eax + 0xec]
00496F52 fsub dword ptr [esi + 0xec]
00496F58 mov dword ptr [esp + 0x14], ecx
00496F5C sub esp, 8
00496F5F fild dword ptr [esp + 0x1c]
00496F63 fmulp st(1)
00496F65 fstp dword ptr [esp + 0x1c]
00496F69 fld dword ptr [esp + 0x1c]
00496F6D fstp dword ptr [esp + 4]
00496F71 fld dword ptr [eax + 0xf0]
00496F77 fsub dword ptr [esi + 0xf0]
00496F7D fstp dword ptr [esp + 0x1c]
00496F81 fld dword ptr [esp + 0x1c]
00496F85 fstp dword ptr [esp]
00496F88 call 0x409760
00496F8D add esp, 8
00496F90 call 0x820230
00496F95 neg ax
00496F98 cmp ax, di
00496F9B mov word ptr [esi + 0x7d4], ax
00496FA2 jge 0x496fab
00496FA4 mov word ptr [esi + 0x7d4], di
00496FAB cmp word ptr [esi + 0x7d4], bp
00496FB2 jle 0x496fbb
00496FB4 mov word ptr [esi + 0x7d4], bp
00496FBB mov word ptr [esi + 0x7d0], 1
00496FC4 cmp word ptr [esi + 0x13e], 2
00496FCC mov ebp, 0x14
00496FD1 jne 0x496ff0
00496FD3 cmp dword ptr [esi + 0x144], ebp
00496FD9 jle 0x496ff0
00496FDB mov edx, dword ptr [esi]
00496FDD mov eax, dword ptr [edx + 0x14]
00496FE0 mov ecx, esi
00496FE2 call eax
00496FE4 fld dword ptr [0x85bc68]
00496FEA fstp dword ptr [esi + 0x100]
00496FF0 cmp dword ptr [esi + 0x144], 0
00496FF7 jne 0x497022
00496FF9 cmp word ptr [esi + 0x142], 0
00497001 jne 0x497022
00497003 cmp word ptr [esi + 0x140], 0
0049700B jne 0x497022
0049700D cmp word ptr [esi + 0x13e], 4
00497015 jne 0x49703e
00497017 mov edx, dword ptr [esi]
00497019 mov eax, dword ptr [edx + 8]
0049701C push 9
0049701E mov ecx, esi
00497020 call eax
00497022 cmp word ptr [esi + 0x13e], 4
0049702A jne 0x49703e
0049702C cmp dword ptr [esi + 0x144], 0xf
00497033 jle 0x49703e
00497035 mov edx, dword ptr [esi]
00497037 mov eax, dword ptr [edx + 0x14]
0049703A mov ecx, esi
0049703C call eax
0049703E cmp dword ptr [esi + 0x144], 0
00497045 jne 0x49711c
0049704B cmp word ptr [esi + 0x142], 0
00497053 jne 0x49711c
00497059 cmp word ptr [esi + 0x140], 0
00497061 jne 0x49711c
00497067 cmp word ptr [esi + 0x13e], 6
0049706F jne 0x497143
00497075 fld dword ptr [0x85bbe4]
0049707B sub esp, 8
0049707E fstp dword ptr [esp + 4]
00497082 mov ecx, esi
00497084 fld dword ptr [0x85bbe0]
0049708A fstp dword ptr [esp]
0049708D call 0x4877c0
00497092 mov eax, dword ptr [esi + 0x170]
00497098 movsx ecx, byte ptr [esi + 0x104]
0049709F fld dword ptr [eax + 0xec]
004970A5 fsub dword ptr [esi + 0xec]
004970AB mov dword ptr [esp + 0x14], ecx
004970AF sub esp, 8
004970B2 fild dword ptr [esp + 0x1c]
004970B6 fmulp st(1)
004970B8 fstp dword ptr [esp + 0x1c]
004970BC fld dword ptr [esp + 0x1c]
004970C0 fstp dword ptr [esp + 4]
004970C4 fld dword ptr [eax + 0xf0]
004970CA fsub dword ptr [esi + 0xf0]
004970D0 fstp dword ptr [esp + 0x1c]
004970D4 fld dword ptr [esp + 0x1c]
004970D8 fstp dword ptr [esp]
004970DB call 0x409760
004970E0 add esp, 8
004970E3 call 0x820230
004970E8 neg ax
004970EB cmp ax, di
004970EE mov word ptr [esi + 0x7d4], ax
004970F5 jge 0x4970fe
004970F7 mov word ptr [esi + 0x7d4], di
004970FE mov eax, 0x3c
00497103 cmp word ptr [esi + 0x7d4], ax
0049710A jle 0x497113
0049710C mov word ptr [esi + 0x7d4], ax
00497113 mov word ptr [esi + 0x7d0], 1
0049711C cmp word ptr [esi + 0x13e], 6
00497124 jne 0x497143
00497126 cmp dword ptr [esi + 0x144], ebp
0049712C jle 0x497143
0049712E mov edx, dword ptr [esi]
00497130 mov eax, dword ptr [edx + 0x14]
00497133 mov ecx, esi
00497135 call eax
00497137 fld dword ptr [0x85bc68]
0049713D fstp dword ptr [esi + 0x100]
00497143 cmp dword ptr [esi + 0x144], 0
0049714A jne 0x497174
0049714C cmp word ptr [esi + 0x142], 0
00497154 jne 0x497174
00497156 cmp word ptr [esi + 0x140], 0
0049715E jne 0x497174
00497160 cmp word ptr [esi + 0x13e], bx
00497167 jne 0x497174
00497169 mov edx, dword ptr [esi]
0049716B mov eax, dword ptr [edx + 8]
0049716E push 9
00497170 mov ecx, esi
00497172 call eax
00497174 movzx eax, word ptr [esi + 0x7d0]
0049717B test ax, ax
0049717E jle 0x4a3dcc
00497184 movsx eax, ax
00497187 cdq 
00497188 mov ecx, 3
0049718D idiv ecx
0049718F cmp byte ptr [esi + 0x7f4], 0
00497196 jne 0x497263
0049719C cmp edx, 1
0049719F jne 0x49604a
004971A5 cmp word ptr [esi + 0x7d2], 5
004971AD jge 0x49604a
004971B3 mov edi, edx
004971B5 push 0xa
004971B7 mov ecx, esi
004971B9 mov dword ptr [esi + 0x190], edi
004971BF call 0x487870
004971C4 cmp word ptr [esi + 0x7d2], 0
004971CC jne 0x4971dc
004971CE push 0x2d
004971D0 push 0xc8
004971D5 mov ecx, esi
004971D7 call 0x47a9e0
004971DC movsx eax, word ptr [esi + 0x7d2]
004971E3 sub eax, 2
004971E6 lea edx, [eax + eax*4]
004971E9 mov dword ptr [esp + 0x14], edx
004971ED push 3
004971EF lea ecx, [esp + 0x604]
004971F6 fild dword ptr [esp + 0x18]
004971FA push ecx
004971FB push edi
004971FC fadd dword ptr [esi + 0x7f0]
00497202 fstp dword ptr [esp + 0x60c]
00497209 fld dword ptr [0x85b3b0]
0049720F fstp dword ptr [esp + 0x610]
00497216 fldz 
00497218 fstp dword ptr [esp + 0x614]
0049721F movzx eax, byte ptr [esi + 0x104]
00497226 fld dword ptr [esi + 0xf0]
0049722C fadd qword ptr [0x85bbd8]
00497232 movsx edx, al
00497235 push eax
00497236 sub esp, 8
00497239 imul edx, edx, 0x43
0049723C fstp dword ptr [esp + 0x2c]
00497240 fld dword ptr [esp + 0x2c]
00497244 fstp dword ptr [esp + 4]
00497248 mov dword ptr [esp + 0x2c], edx
0049724C fild dword ptr [esp + 0x2c]
00497250 fadd dword ptr [esi + 0xec]
00497256 fstp dword ptr [esp + 0x2c]
0049725A fld dword ptr [esp + 0x2c]
0049725E jmp 0x496c5b
00497263 cmp edx, 1
00497266 jne 0x49604a
0049726C cmp word ptr [esi + 0x7d2], 5
00497274 jge 0x49604a
0049727A push 0xa
0049727C mov ecx, esi
0049727E mov dword ptr [esi + 0x190], edx
00497284 call 0x487870
00497289 cmp word ptr [esi + 0x7d2], 0
00497291 jne 0x4972a1
00497293 push 0x2d
00497295 push 0xc8
0049729A mov ecx, esi
0049729C call 0x47a9e0
004972A1 movsx eax, word ptr [esi + 0x7d2]
004972A8 sub eax, 2
004972AB lea edx, [eax + eax*4]
004972AE mov dword ptr [esp + 0x14], edx
004972B2 lea edi, [esi + 4]
004972B5 mov ebp, 2
004972BA fild dword ptr [esp + 0x14]
004972BE mov ebx, 0x1e
004972C3 fadd dword ptr [esi + 0x7f0]
004972C9 fstp dword ptr [esp + 0x338]
004972D0 fld dword ptr [0x85b3b0]
004972D6 fstp dword ptr [esp + 0x33c]
004972DD fldz 
004972DF fstp dword ptr [esp + 0x340]
004972E6 push ebx
004972E7 push -0x1e
004972E9 mov ecx, edi
004972EB call 0x438c40
004972F0 mov dword ptr [esp + 0x14], eax
004972F4 fild dword ptr [esp + 0x14]
004972F8 push 5
004972FA push 0
004972FC mov ecx, edi
004972FE fadd dword ptr [esi + 0x7f0]
00497304 fstp dword ptr [esp + 0x340]
0049730B call 0x438c40
00497310 mov ecx, 0xf
00497315 sub ecx, eax
00497317 mov dword ptr [esp + 0x14], ecx
0049731B fild dword ptr [esp + 0x14]
0049731F push 3
00497321 lea edx, [esp + 0x33c]
00497328 push edx
00497329 fstp dword ptr [esp + 0x344]
00497330 movzx eax, byte ptr [esi + 0x104]
00497337 fld dword ptr [esi + 0xf0]
0049733D push 1
0049733F fadd qword ptr [0x85bbd8]
00497345 push eax
00497346 movsx eax, al
00497349 fstp dword ptr [esp + 0x24]
0049734D fld dword ptr [esp + 0x24]
00497351 imul eax, eax, 0x43
00497354 sub esp, 8
00497357 mov dword ptr [esp + 0x2c], eax
0049735B mov ecx, esi
0049735D fstp dword ptr [esp + 4]
00497361 fild dword ptr [esp + 0x2c]
00497365 fadd dword ptr [esi + 0xec]
0049736B fstp dword ptr [esp + 0x2c]
0049736F fld dword ptr [esp + 0x2c]
00497373 fstp dword ptr [esp]
00497376 push 0x320
0049737B call 0x46eb30
00497380 sub ebp, 1
00497383 jne 0x4972e6
00497389 jmp 0x496039
