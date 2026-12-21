RANGE 46c300 46c880
0046c300 call 0x433a50
0046c305 mov ecx, esi
0046c307 mov dword ptr [esp + 0x14], 0xffffffff
0046c30f call 0x431dc0
0046c314 mov ecx, dword ptr [esp + 0xc]
0046c318 mov dword ptr fs:[0], ecx
0046c31f pop ecx
0046c320 pop esi
0046c321 add esp, 0x10
0046c324 ret 
0046c325 int3 
0046c326 int3 
0046c327 int3 
0046c328 int3 
0046c329 int3 
0046c32a int3 
0046c32b int3 
0046c32c int3 
0046c32d int3 
0046c32e int3 
0046c32f int3 
0046c330 push -1
0046c332 push 0x851585
0046c337 mov eax, dword ptr fs:[0]
0046c33d push eax
0046c33e sub esp, 8
0046c341 push ebx
0046c342 push ebp
0046c343 push esi
0046c344 push edi
0046c345 mov eax, dword ptr [0x8943b8]
0046c34a xor eax, esp
0046c34c push eax
0046c34d lea eax, [esp + 0x1c]
0046c351 mov dword ptr fs:[0], eax
0046c357 mov esi, ecx
0046c359 mov dword ptr [esp + 0x14], esi
0046c35d call 0x46b7f0
0046c362 xor ebx, ebx
0046c364 mov dword ptr [esi], 0x85a45c
0046c36a mov dword ptr [esi + 0x354], ebx
0046c370 mov ebp, 0x8576ac
0046c375 mov dword ptr [esi + 0x35c], ebx
0046c37b mov dword ptr [esp + 0x24], ebx
0046c37f mov dword ptr [esi + 0x358], ebp
0046c385 mov dword ptr [esi + 0x3ec], ebx
0046c38b mov dword ptr [esi + 0x3f4], ebx
0046c391 mov dword ptr [esi + 0x3f0], ebp
0046c397 lea edi, [esi + 0x57c]
0046c39d mov ecx, edi
0046c39f mov byte ptr [esp + 0x24], 2
0046c3a4 call 0x431d40
0046c3a9 mov dword ptr [edi + 0x24], ebx
0046c3ac mov dword ptr [edi + 0x28], ebx
0046c3af mov dword ptr [edi + 0x2c], ebx
0046c3b2 mov dword ptr [edi + 0x30], ebx
0046c3b5 mov dword ptr [edi + 0x38], ebx
0046c3b8 mov dword ptr [edi + 0x3c], ebx
0046c3bb mov dword ptr [edi + 0x40], ebx
0046c3be mov dword ptr [edi + 0x44], ebx
0046c3c1 mov dword ptr [esi + 0x5ec], ebx
0046c3c7 mov dword ptr [esi + 0x5f0], ebx
0046c3cd mov dword ptr [esi + 0x5f4], ebx
0046c3d3 mov dword ptr [esi + 0x5f8], ebx
0046c3d9 mov dword ptr [esi + 0x600], ebx
0046c3df mov dword ptr [esi + 0x604], ebx
0046c3e5 mov dword ptr [esi + 0x608], ebx
0046c3eb mov dword ptr [esi + 0x60c], ebx
0046c3f1 mov dword ptr [esi + 0x614], ebx
0046c3f7 mov dword ptr [esi + 0x610], ebp
0046c3fd mov dword ptr [esi + 0x700], ebx
0046c403 mov dword ptr [esi + 0x704], ebx
0046c409 mov dword ptr [esi + 0x708], ebx
0046c40f mov dword ptr [esi + 0x70c], ebx
0046c415 lea ecx, [esi + 0x714]
0046c41b mov byte ptr [esp + 0x24], 7
0046c420 call 0x463300
0046c425 mov dword ptr [esi + 0x730], ebx
0046c42b mov dword ptr [esi + 0x734], ebx
0046c431 mov dword ptr [esi + 0x738], ebx
0046c437 mov dword ptr [esi + 0x73c], ebx
0046c43d mov dword ptr [esi + 0x7b4], ebx
0046c443 mov dword ptr [esi + 0x7b8], ebx
0046c449 mov dword ptr [esi + 0x7bc], ebx
0046c44f mov dword ptr [esi + 0x7c0], ebx
0046c455 push 0xc
0046c457 mov byte ptr [esp + 0x28], 0xa
0046c45c mov dword ptr [esi + 0x16c], esi
0046c462 mov dword ptr [esi + 0x168], esi
0046c468 call 0x81fbdc
0046c46d mov ebp, eax
0046c46f add esp, 4
0046c472 mov dword ptr [esp + 0x18], ebp
0046c476 cmp ebp, ebx
0046c478 mov byte ptr [esp + 0x24], 0xb
0046c47d je 0x46c48d
0046c47f push 0x89aae8
0046c484 mov ecx, ebp
0046c486 call 0x46c230
0046c48b jmp 0x46c48f
0046c48d xor ebp, ebp
0046c48f push 0x10
0046c491 mov byte ptr [esp + 0x28], 0xa
0046c496 mov dword ptr [esi + 0x160], ebp
0046c49c call 0x81fbdc
0046c4a1 add esp, 4
0046c4a4 mov dword ptr [esp + 0x18], eax
0046c4a8 cmp eax, ebx
0046c4aa mov byte ptr [esp + 0x24], 0xc
0046c4af je 0x46c4bf
0046c4b1 push 0x89aac4
0046c4b6 mov ecx, eax
0046c4b8 call 0x46bfc0
0046c4bd jmp 0x46c4c1
0046c4bf xor eax, eax
0046c4c1 push 0x400
0046c4c6 mov byte ptr [esp + 0x28], 0xa
0046c4cb mov dword ptr [esi + 0x130], eax
0046c4d1 call 0x7fb991
0046c4d6 mov ebp, eax
0046c4d8 add esp, 4
0046c4db mov dword ptr [esp + 0x18], ebp
0046c4df cmp ebp, ebx
0046c4e1 mov byte ptr [esp + 0x24], 0xd
0046c4e6 je 0x46c4fc
0046c4e8 push 0x414cd0
0046c4ed push 0x100
0046c4f2 push 4
0046c4f4 push ebp
0046c4f5 call 0x401220
0046c4fa jmp 0x46c4fe
0046c4fc xor ebp, ebp
0046c4fe mov dword ptr [esi + 0x164], ebp
0046c504 mov ebp, dword ptr [esp + 0x2c]
0046c508 mov dword ptr [esi + 0x750], ebx
0046c50e mov eax, dword ptr [ebp]
0046c511 mov dword ptr [esi + 0x34c], eax
0046c517 mov cl, byte ptr [ebp + 5]
0046c51a mov byte ptr [esi + 0x351], cl
0046c520 mov dl, byte ptr [ebp + 4]
0046c523 lea eax, [ebp + 8]
0046c526 push eax
0046c527 mov ecx, edi
0046c529 mov byte ptr [esp + 0x28], 0xa
0046c52e mov byte ptr [esi + 0x350], dl
0046c534 call 0x435d50
0046c539 mov eax, dword ptr [ebp + 0x1c]
0046c53c mov dword ptr [esi + 0x750], eax
0046c542 cmp eax, ebx
0046c544 mov eax, esi
0046c546 jne 0x46c553
0046c548 mov cl, byte ptr [ebp + 6]
0046c54b mov byte ptr [esi + 0x7cc], cl
0046c551 jmp 0x46c559
0046c553 mov byte ptr [esi + 0x7cc], bl
0046c559 mov ecx, dword ptr [esp + 0x1c]
0046c55d mov dword ptr fs:[0], ecx
0046c564 pop ecx
0046c565 pop edi
0046c566 pop esi
0046c567 pop ebp
0046c568 pop ebx
0046c569 add esp, 0x14
0046c56c ret 4
0046c56f int3 
0046c570 push -1
0046c572 push 0x851652
0046c577 mov eax, dword ptr fs:[0]
0046c57d push eax
0046c57e sub esp, 0xc
0046c581 push ebx
0046c582 push ebp
0046c583 push esi
0046c584 push edi
0046c585 mov eax, dword ptr [0x8943b8]
0046c58a xor eax, esp
0046c58c push eax
0046c58d lea eax, [esp + 0x20]
0046c591 mov dword ptr fs:[0], eax
0046c597 mov esi, ecx
0046c599 mov dword ptr [esp + 0x1c], esi
0046c59d mov dword ptr [esi], 0x85a45c
0046c5a3 mov eax, dword ptr [0x89aac8]
0046c5a8 test eax, eax
0046c5aa mov dword ptr [esp + 0x28], 0xa
0046c5b2 jne 0x46c5b8
0046c5b4 xor ebp, ebp
0046c5b6 jmp 0x46c5c3
0046c5b8 mov ebp, dword ptr [0x89aacc]
0046c5be sub ebp, eax
0046c5c0 sar ebp, 2
0046c5c3 mov edi, dword ptr [esi + 0x130]
0046c5c9 mov ecx, dword ptr [edi + 4]
0046c5cc test ecx, ecx
0046c5ce je 0x46c630
0046c5d0 mov eax, dword ptr [edi + 8]
0046c5d3 sub eax, ecx
0046c5d5 sar eax, 2
0046c5d8 cmp ebp, eax
0046c5da jae 0x46c630
0046c5dc mov ebx, ecx
0046c5de test ebx, ebx
0046c5e0 je 0x46c62b
0046c5e2 mov ecx, dword ptr [edi + 8]
0046c5e5 mov eax, ecx
0046c5e7 sub eax, ebx
0046c5e9 sar eax, 2
0046c5ec cmp eax, ebp
0046c5ee jbe 0x46c62b
0046c5f0 cmp ebx, ecx
0046c5f2 jbe 0x46c5f9
0046c5f4 call 0x81ff70
0046c5f9 mov dword ptr [esp + 0x18], ebx
0046c5fd lea ebx, [ebx + ebp*4]
0046c600 cmp ebx, dword ptr [edi + 8]
0046c603 ja 0x46c60a
0046c605 cmp ebx, dword ptr [edi + 4]
0046c608 jae 0x46c60f
0046c60a call 0x81ff70
0046c60f cmp ebx, dword ptr [edi + 8]
0046c612 jb 0x46c619
0046c614 call 0x81ff70
0046c619 mov eax, dword ptr [ebx]
0046c61b push eax
0046c61c mov ecx, 0x89ff08
0046c621 call 0x405110
0046c626 add ebp, 1
0046c629 jmp 0x46c5c3
0046c62b jmp 0x40c660
0046c630 mov ebp, dword ptr [edi + 8]
0046c633 cmp dword ptr [edi + 4], ebp
0046c636 jbe 0x46c63d
0046c638 call 0x81ff70
0046c63d mov ebx, dword ptr [edi + 4]
0046c640 cmp ebx, dword ptr [edi + 8]
0046c643 jbe 0x46c64a
0046c645 call 0x81ff70
0046c64a push ebp
0046c64b push edi
0046c64c push ebx
0046c64d push edi
0046c64e lea ecx, [esp + 0x24]
0046c652 push ecx
0046c653 mov ecx, edi
0046c655 call 0x40c580
0046c65a xor ebp, ebp
0046c65c xor edi, edi
0046c65e cmp dword ptr [esi + 0x73c], ebp
0046c664 mov dword ptr [esp + 0x14], edi
0046c668 ja 0x46c834
0046c66e lea ebx, [esi + 0x72c]
0046c674 mov ecx, ebx
0046c676 call 0x413c70
0046c67b mov eax, dword ptr [esi + 0x354]
0046c681 push eax
0046c682 mov ecx, 0x89ff08
0046c687 call 0x405110
0046c68c xor edi, edi
0046c68e mov edi, edi
0046c690 mov ecx, dword ptr [esi + 0x164]
0046c696 mov edx, dword ptr [edi + ecx]
0046c699 push edx
0046c69a mov ecx, 0x89f9f8
0046c69f call 0x401bd0
0046c6a4 add edi, 4
0046c6a7 cmp edi, 0x400
0046c6ad jb 0x46c690
0046c6af mov eax, dword ptr [esi + 0x164]
0046c6b5 push eax
0046c6b6 call 0x820846
0046c6bb mov ecx, dword ptr [esi + 0x6f8]
0046c6c1 add esp, 4
0046c6c4 cmp ecx, ebp
0046c6c6 je 0x46c6d0
0046c6c8 mov eax, dword ptr [ecx]
0046c6ca mov edx, dword ptr [eax]
0046c6cc push 1
0046c6ce call edx
0046c6d0 mov edi, dword ptr [esi + 0x130]
0046c6d6 cmp edi, ebp
0046c6d8 je 0x46c6fc
0046c6da mov eax, dword ptr [edi + 4]
0046c6dd cmp eax, ebp
0046c6df je 0x46c6ea
0046c6e1 push eax
0046c6e2 call 0x81f6fa
0046c6e7 add esp, 4
0046c6ea push edi
0046c6eb mov dword ptr [edi + 4], ebp
0046c6ee mov dword ptr [edi + 8], ebp
0046c6f1 mov dword ptr [edi + 0xc], ebp
0046c6f4 call 0x81f6fa
0046c6f9 add esp, 4
0046c6fc mov edi, dword ptr [esi + 0x160]
0046c702 cmp edi, ebp
0046c704 je 0x46c733
0046c706 mov eax, dword ptr [edi + 4]
0046c709 mov ecx, dword ptr [eax]
0046c70b push eax
0046c70c push edi
0046c70d push ecx
0046c70e push edi
0046c70f lea eax, [esp + 0x24]
0046c713 push eax
0046c714 mov ecx, edi
0046c716 call 0x43a180
0046c71b mov eax, dword ptr [edi + 4]
0046c71e push eax
0046c71f call 0x81f6fa
0046c724 push edi
0046c725 mov dword ptr [edi + 4], ebp
0046c728 mov dword ptr [edi + 8], ebp
0046c72b call 0x81f6fa
0046c730 add esp, 8
0046c733 lea ecx, [esi + 0x7b0]
0046c739 call 0x433a50
0046c73e mov ecx, ebx
0046c740 call 0x413c70
0046c745 mov ecx, dword ptr [esi + 0x718]
0046c74b mov eax, dword ptr [ecx]
0046c74d mov dword ptr [ecx], ecx
0046c74f mov ecx, dword ptr [esi + 0x718]
0046c755 mov dword ptr [ecx + 4], ecx
0046c758 cmp eax, dword ptr [esi + 0x718]
0046c75e mov dword ptr [esi + 0x71c], ebp
0046c764 mov ebx, 0x857658
0046c769 je 0x46c788
0046c76b jmp 0x46c770
0046c76d lea ecx, [ecx]
0046c770 mov edi, dword ptr [eax]
0046c772 push eax
0046c773 mov dword ptr [eax + 8], ebx
0046c776 call 0x81f6fa
0046c77b add esp, 4
0046c77e cmp edi, dword ptr [esi + 0x718]
0046c784 mov eax, edi
0046c786 jne 0x46c770
0046c788 mov eax, dword ptr [esi + 0x718]
0046c78e push eax
0046c78f call 0x81f6fa
0046c794 add esp, 4
0046c797 lea ecx, [esi + 0x6fc]
0046c79d mov dword ptr [esi + 0x718], ebp
0046c7a3 mov byte ptr [esp + 0x28], 6
0046c7a8 call 0x467960
0046c7ad lea ecx, [esi + 0x5fc]
0046c7b3 mov dword ptr [esi + 0x610], ebx
0046c7b9 call 0x433a50
0046c7be lea ecx, [esi + 0x5e8]
0046c7c4 call 0x468c80
0046c7c9 lea edi, [esi + 0x57c]
0046c7cf mov dword ptr [esp + 0x14], edi
0046c7d3 mov ecx, edi
0046c7d5 mov byte ptr [esp + 0x28], 0xd
0046c7da call 0x435a40
0046c7df lea ecx, [edi + 0x34]
0046c7e2 call 0x433a50
0046c7e7 lea ecx, [edi + 0x20]
0046c7ea call 0x433a50
0046c7ef mov ecx, edi
0046c7f1 mov byte ptr [esp + 0x28], 2
0046c7f6 call 0x431dc0
0046c7fb lea ecx, [esi + 0x3ec]
0046c801 mov byte ptr [esp + 0x28], 1
0046c806 call 0x46edc0
0046c80b mov ecx, esi
0046c80d mov dword ptr [esi + 0x358], ebx
0046c813 call 0x46b600
0046c818 mov ecx, dword ptr [esp + 0x20]
0046c81c mov dword ptr fs:[0], ecx
0046c823 pop ecx
0046c824 pop edi
0046c825 pop esi
0046c826 pop ebp
0046c827 pop ebx
0046c828 add esp, 0x18
0046c82b ret 
0046c82c lea esp, [esp]
0046c830 mov edi, dword ptr [esp + 0x14]
0046c834 mov eax, dword ptr [esi + 0x73c]
0046c83a cmp eax, edi
0046c83c jbe 0x46c8d4
0046c842 mov ebx, dword ptr [esi + 0x738]
0046c848 lea edx, [ebx + eax]
0046c84b cmp ebx, edx
0046c84d jbe 0x46c854
0046c84f call 0x81ff70
0046c854 mov eax, dword ptr [esi + 0x738]
0046c85a mov ecx, dword ptr [esi + 0x73c]
0046c860 add ebx, edi
0046c862 add ecx, eax
0046c864 cmp ebx, ecx
0046c866 ja 0x46c86c
0046c868 cmp ebx, eax
0046c86a jae 0x46c871
0046c86c call 0x81ff70
0046c871 mov edx, dword ptr [esi + 0x73c]
0046c877 add edx, dword ptr [esi + 0x738]
0046c87d mov edi, ebx
0046c87f .byte 0x8b
RANGE 46df00 46e070
0046df00 xor edi, edi
0046df02 mov ecx, dword ptr [esi + 0x40]
0046df05 test ecx, ecx
0046df07 je 0x46df42
0046df09 mov eax, dword ptr [esi + 0x44]
0046df0c sub eax, ecx
0046df0e sar eax, 2
0046df11 cmp edi, eax
0046df13 jae 0x46df42
0046df15 test ecx, ecx
0046df17 je 0x46df25
0046df19 mov eax, dword ptr [esi + 0x44]
0046df1c sub eax, ecx
0046df1e sar eax, 2
0046df21 cmp edi, eax
0046df23 jb 0x46df2a
0046df25 call 0x81ff70
0046df2a mov ecx, dword ptr [esi + 0x40]
0046df2d mov edx, dword ptr [ecx + edi*4]
0046df30 mov ecx, dword ptr [edx + 0x6f8]
0046df36 mov eax, dword ptr [ecx]
0046df38 mov edx, dword ptr [eax + 0xc]
0046df3b call edx
0046df3d add edi, 1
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
0046dfb8 xor edi, edi
0046dfba lea ebx, [ebx]
0046dfc0 mov ecx, dword ptr [esi + 0x40]
0046dfc3 test ecx, ecx
0046dfc5 je 0x46e000
0046dfc7 mov eax, dword ptr [esi + 0x44]
0046dfca sub eax, ecx
0046dfcc sar eax, 2
0046dfcf cmp edi, eax
0046dfd1 jae 0x46e000
0046dfd3 test ecx, ecx
0046dfd5 je 0x46dfe3
0046dfd7 mov eax, dword ptr [esi + 0x44]
0046dfda sub eax, ecx
0046dfdc sar eax, 2
0046dfdf cmp edi, eax
0046dfe1 jb 0x46dfe8
0046dfe3 call 0x81ff70
0046dfe8 mov edx, dword ptr [esi + 0x40]
0046dfeb mov eax, dword ptr [edx + edi*4]
0046dfee mov ecx, dword ptr [eax + 0x6f8]
0046dff4 mov edx, dword ptr [ecx]
0046dff6 mov eax, dword ptr [edx + 0x10]
0046dff9 call eax
0046dffb add edi, 1
0046dffe jmp 0x46dfc0
0046e000 pop edi
0046e001 pop esi
0046e002 ret 
0046e003 int3 
0046e004 int3 
0046e005 int3 
0046e006 int3 
0046e007 int3 
0046e008 int3 
0046e009 int3 
0046e00a int3 
0046e00b int3 
0046e00c int3 
0046e00d int3 
0046e00e int3 
0046e00f int3 
0046e010 push esi
0046e011 push edi
0046e012 mov esi, ecx
0046e014 xor edi, edi
0046e016 mov ecx, dword ptr [esi + 0x40]
0046e019 test ecx, ecx
0046e01b je 0x46e04e
0046e01d mov eax, dword ptr [esi + 0x44]
0046e020 sub eax, ecx
0046e022 sar eax, 2
0046e025 cmp edi, eax
0046e027 jae 0x46e04e
0046e029 test ecx, ecx
0046e02b je 0x46e039
0046e02d mov eax, dword ptr [esi + 0x44]
0046e030 sub eax, ecx
0046e032 sar eax, 2
0046e035 cmp edi, eax
0046e037 jb 0x46e03e
0046e039 call 0x81ff70
0046e03e mov eax, dword ptr [esi + 0x40]
0046e041 mov ecx, dword ptr [eax + edi*4]
0046e044 call 0x463550
0046e049 add edi, 1
0046e04c jmp 0x46e016
0046e04e xor edi, edi
0046e050 mov ecx, dword ptr [esi + 0x40]
0046e053 test ecx, ecx
0046e055 je 0x46e088
0046e057 mov eax, dword ptr [esi + 0x44]
0046e05a sub eax, ecx
0046e05c sar eax, 2
0046e05f cmp edi, eax
0046e061 jae 0x46e088
0046e063 test ecx, ecx
0046e065 je 0x46e073
0046e067 mov eax, dword ptr [esi + 0x44]
0046e06a sub eax, ecx
0046e06c sar eax, 2
0046e06f .byte 0x3b
RANGE 46d580 46d7a0
0046d580 add al, 0x3b
0046d582 clc 
0046d583 jae 0x46d58a
0046d585 call 0x81ff70
0046d58a lea eax, [ebp + 0x18]
0046d58d push eax
0046d58e sub esp, 0xc
0046d591 mov eax, esp
0046d593 mov dword ptr [eax], 0
0046d599 mov dword ptr [eax + 4], esi
0046d59c mov dword ptr [eax + 8], edi
0046d59f sub esp, 0xc
0046d5a2 mov eax, esp
0046d5a4 mov dword ptr [eax + 8], ebx
0046d5a7 mov dword ptr [eax], 0
0046d5ad mov dword ptr [eax + 4], esi
0046d5b0 call 0x46cc30
0046d5b5 add esp, 0x1c
0046d5b8 mov ecx, dword ptr [ebp - 0xc]
0046d5bb mov dword ptr fs:[0], ecx
0046d5c2 pop ecx
0046d5c3 pop edi
0046d5c4 pop esi
0046d5c5 pop ebx
0046d5c6 mov esp, ebp
0046d5c8 pop ebp
0046d5c9 ret 0x14
0046d5cc int3 
0046d5cd int3 
0046d5ce int3 
0046d5cf int3 
0046d5d0 push ecx
0046d5d1 push esi
0046d5d2 push edi
0046d5d3 mov esi, ecx
0046d5d5 xor edi, edi
0046d5d7 cmp dword ptr [esi + 0x750], edi
0046d5dd je 0x46d7d0
0046d5e3 push ebx
0046d5e4 push ebp
0046d5e5 call 0x46c8e0
0046d5ea mov ecx, dword ptr [esi + 0x770]
0046d5f0 xor ebx, ebx
0046d5f2 mov edx, dword ptr [esi + 0x76c]
0046d5f8 cmp ecx, 1
0046d5fb sete bl
0046d5fe xor ecx, ecx
0046d600 mov eax, dword ptr [esi + 0x75c]
0046d606 mov edi, dword ptr [esi + 0x758]
0046d60c mov ebp, dword ptr [esi + 0x754]
0046d612 add bx, bx
0046d615 cmp edx, 1
0046d618 sete cl
0046d61b xor edx, edx
0046d61d or bx, cx
0046d620 add bx, bx
0046d623 cmp dword ptr [esi + 0x768], 1
0046d62a sete dl
0046d62d xor ecx, ecx
0046d62f or bx, dx
0046d632 add bx, bx
0046d635 cmp dword ptr [esi + 0x764], 1
0046d63c sete cl
0046d63f xor edx, edx
0046d641 or bx, cx
0046d644 mov ecx, dword ptr [esi + 0x760]
0046d64a add bx, bx
0046d64d cmp ecx, 1
0046d650 sete dl
0046d653 or bx, dx
0046d656 xor edx, edx
0046d658 add bx, bx
0046d65b cmp eax, 1
0046d65e sete dl
0046d661 or bx, dx
0046d664 xor edx, edx
0046d666 add bx, bx
0046d669 test edi, edi
0046d66b setg dl
0046d66e or bx, dx
0046d671 xor edx, edx
0046d673 add bx, bx
0046d676 test edi, edi
0046d678 setl dl
0046d67b or bx, dx
0046d67e xor edx, edx
0046d680 add bx, bx
0046d683 test ebp, ebp
0046d685 setg dl
0046d688 or bx, dx
0046d68b xor edx, edx
0046d68d add bx, bx
0046d690 test ebp, ebp
0046d692 setl dl
0046d695 or bx, dx
0046d698 movzx edx, bx
0046d69b mov ebx, 1
0046d6a0 cmp eax, ebx
0046d6a2 mov dword ptr [esp + 0x10], edx
0046d6a6 je 0x46d6ff
0046d6a8 cmp ecx, ebx
0046d6aa je 0x46d6ff
0046d6ac cmp dword ptr [esi + 0x764], ebx
0046d6b2 je 0x46d6ff
0046d6b4 cmp dword ptr [esi + 0x768], ebx
0046d6ba je 0x46d6ff
0046d6bc cmp dword ptr [esi + 0x76c], ebx
0046d6c2 je 0x46d6ff
0046d6c4 cmp dword ptr [esi + 0x770], ebx
0046d6ca je 0x46d6ff
0046d6cc cmp word ptr [esi + 0x13c], 0x12c
0046d6d5 jge 0x46d6ed
0046d6d7 mov ecx, esi
0046d6d9 call 0x469f10
0046d6de test al, al
0046d6e0 jne 0x46d6ed
0046d6e2 mov ecx, esi
0046d6e4 call 0x469ef0
0046d6e9 test al, al
0046d6eb je 0x46d6f6
0046d6ed cmp byte ptr [esi + 0x7ac], 0
0046d6f4 jg 0x46d770
0046d6f6 mov ecx, esi
0046d6f8 call 0x46cac0
0046d6fd jmp 0x46d770
0046d6ff xor edx, edx
0046d701 cmp eax, ebx
0046d703 sete dl
0046d706 xor eax, eax
0046d708 cmp ecx, ebx
0046d70a sete al
0046d70d xor ecx, ecx
0046d70f cmp dword ptr [esi + 0x764], ebx
0046d715 mov byte ptr [esi + 0x7ac], 0xa
0046d71c sete cl
0046d71f mov dword ptr [esi + 0x77c], edx
0046d725 xor edx, edx
0046d727 cmp dword ptr [esi + 0x768], ebx
0046d72d mov dword ptr [esi + 0x780], eax
0046d733 sete dl
0046d736 xor eax, eax
0046d738 cmp dword ptr [esi + 0x76c], ebx
0046d73e mov dword ptr [esi + 0x784], ecx
0046d744 sete al
0046d747 xor ecx, ecx
0046d749 cmp dword ptr [esi + 0x770], ebx
0046d74f mov dword ptr [esi + 0x774], ebp
0046d755 sete cl
0046d758 mov dword ptr [esi + 0x778], edi
0046d75e mov dword ptr [esi + 0x788], edx
0046d764 mov dword ptr [esi + 0x78c], eax
0046d76a mov dword ptr [esi + 0x790], ecx
0046d770 mov al, byte ptr [esi + 0x7ac]
0046d776 test al, al
0046d778 je 0x46d782
0046d77a sub al, bl
0046d77c mov byte ptr [esi + 0x7ac], al
0046d782 lea edx, [esp + 0x10]
0046d786 lea edi, [esi + 0x7b0]
0046d78c push edx
0046d78d mov ecx, edi
0046d78f call 0x42cf90
0046d794 mov eax, dword ptr [edi + 0x10]
0046d797 xor edx, edx
0046d799 cmp eax, edx
0046d79b je 0x46d7c0
0046d79d add dword ptr [edi + 0xc], ebx
RANGE 46df20 46dff0
0046df20 add bh, byte ptr [ebx]
0046df22 clc 
0046df23 jb 0x46df2a
0046df25 call 0x81ff70
0046df2a mov ecx, dword ptr [esi + 0x40]
0046df2d mov edx, dword ptr [ecx + edi*4]
0046df30 mov ecx, dword ptr [edx + 0x6f8]
0046df36 mov eax, dword ptr [ecx]
0046df38 mov edx, dword ptr [eax + 0xc]
0046df3b call edx
0046df3d add edi, 1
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
0046dfb8 xor edi, edi
0046dfba lea ebx, [ebx]
0046dfc0 mov ecx, dword ptr [esi + 0x40]
0046dfc3 test ecx, ecx
0046dfc5 je 0x46e000
0046dfc7 mov eax, dword ptr [esi + 0x44]
0046dfca sub eax, ecx
0046dfcc sar eax, 2
0046dfcf cmp edi, eax
0046dfd1 jae 0x46e000
0046dfd3 test ecx, ecx
0046dfd5 je 0x46dfe3
0046dfd7 mov eax, dword ptr [esi + 0x44]
0046dfda sub eax, ecx
0046dfdc sar eax, 2
0046dfdf cmp edi, eax
0046dfe1 jb 0x46dfe8
0046dfe3 call 0x81ff70
0046dfe8 mov edx, dword ptr [esi + 0x40]
0046dfeb mov eax, dword ptr [edx + edi*4]
0046dfee .byte 0x8b
0046dfef .byte 0x88
RANGE 497a40 497b50
00497a40 movzx eax, word ptr [esi + 0x13e]
00497a47 test ax, ax
00497a4a jne 0x497a56
00497a4c cmp word ptr [esi + 0x140], 8
00497a54 jge 0x497a66
00497a56 cmp ax, 2
00497a5a jne 0x497a9b
00497a5c cmp word ptr [esi + 0x140], 4
00497a64 jl 0x497a9b
00497a66 fld dword ptr [0x85bc6c]
00497a6c mov ecx, esi
00497a6e fstp dword ptr [esi + 0x100]
00497a74 fld dword ptr [esi + 0xf8]
00497a7a fsub qword ptr [0x85b848]
00497a80 fstp dword ptr [esi + 0xf8]
00497a86 call 0x487ea0
00497a8b test al, al
00497a8d je 0x497a9b
00497a8f mov ecx, esi
00497a91 call 0x4636b0
00497a96 jmp 0x49295d
00497a9b cmp dword ptr [esi + 0x764], 0
00497aa2 jne 0x497aab
00497aa4 mov byte ptr [esi + 0x7f4], 0
00497aab mov ecx, esi
00497aad call 0x438c60
00497ab2 test al, al
00497ab4 je 0x497ac1
00497ab6 mov edx, dword ptr [esi]
00497ab8 mov eax, dword ptr [edx + 8]
00497abb push 0
00497abd mov ecx, esi
00497abf call eax
00497ac1 mov eax, dword ptr [esi + 0x144]
00497ac7 test eax, eax
00497ac9 jne 0x497afe
00497acb cmp word ptr [esi + 0x142], ax
00497ad2 jne 0x497afe
00497ad4 cmp word ptr [esi + 0x140], ax
00497adb jne 0x497afe
00497add mov ebp, 1
00497ae2 cmp word ptr [esi + 0x13e], bp
00497ae9 jne 0x497b03
00497aeb mov edx, dword ptr [esi]
00497aed mov eax, dword ptr [edx + 8]
00497af0 push 9
00497af2 mov ecx, esi
00497af4 call eax
00497af6 pop edi
00497af7 pop esi
00497af8 pop ebp
00497af9 pop ebx
00497afa mov esp, ebp
00497afc pop ebp
00497afd ret 
00497afe mov ebp, 1
00497b03 test eax, eax
00497b05 jne 0x497b23
00497b07 cmp word ptr [esi + 0x142], ax
00497b0e jne 0x497b23
00497b10 cmp word ptr [esi + 0x140], ax
00497b17 jne 0x497b23
00497b19 cmp word ptr [esi + 0x13e], 3
00497b21 je 0x497aeb
00497b23 cmp word ptr [esi + 0x13e], 0
00497b2b mov edi, 0xfffffff6
00497b30 jne 0x497cf7
00497b36 movzx eax, word ptr [esi + 0x142]
00497b3d test ax, ax
00497b40 jne 0x497cf7
00497b46 cmp word ptr [esi + 0x140], 4
00497b4e jne 0x497ba3
RANGE 493b03 493b65
00493b03 mov ecx, esi
00493b05 call 0x487ea0
00493b0a test al, al
00493b0c je 0x4a3dcc
00493b12 mov ecx, esi
00493b14 call 0x4397f0
00493b19 fstp dword ptr [esi + 0xf0]
00493b1f fldz 
00493b21 fstp dword ptr [esi + 0xf8]
00493b27 cmp word ptr [esi + 0x13e], 5
00493b2f jge 0x493b4f
00493b31 lea ecx, [esi + 4]
00493b34 call 0x438bb0
00493b39 mov eax, dword ptr [esi]
00493b3b mov edx, dword ptr [eax + 8]
00493b3e push 0xd7
00493b43 mov ecx, esi
00493b45 call edx
00493b47 pop edi
00493b48 pop esi
00493b49 pop ebp
00493b4a pop ebx
00493b4b mov esp, ebp
00493b4d pop ebp
00493b4e ret 
00493b4f mov eax, dword ptr [esi]
00493b51 mov edx, dword ptr [eax + 8]
00493b54 push 0xa
00493b56 mov ecx, esi
00493b58 call edx
00493b5a mov ecx, esi
00493b5c call 0x4636b0
00493b61 pop edi
00493b62 pop esi
00493b63 pop ebp
00493b64 pop ebx
RANGE 487ea0 487fd0
00487ea0 sub esp, 8
00487ea3 push esi
00487ea4 mov esi, ecx
00487ea6 fld dword ptr [esi + 0xf0]
00487eac fstp qword ptr [esp + 4]
00487eb0 call 0x4397f0
00487eb5 fcomp qword ptr [esp + 4]
00487eb9 fnstsw ax
00487ebb test ah, 1
00487ebe jne 0x487ee2
00487ec0 fldz 
00487ec2 fcomp dword ptr [esi + 0xf8]
00487ec8 fnstsw ax
00487eca test ah, 0x41
00487ecd jne 0x487ee2
00487ecf cmp byte ptr [esi + 0x4c4], 0
00487ed6 jne 0x487ee2
00487ed8 mov eax, 1
00487edd pop esi
00487ede add esp, 8
00487ee1 ret 
00487ee2 xor eax, eax
00487ee4 pop esi
00487ee5 add esp, 8
00487ee8 ret 
00487ee9 int3 
00487eea int3 
00487eeb int3 
00487eec int3 
00487eed int3 
00487eee int3 
00487eef int3 
00487ef0 fldz 
00487ef2 sub esp, 0x1c
00487ef5 push ebx
00487ef6 push ebp
00487ef7 push esi
00487ef8 mov esi, ecx
00487efa movzx eax, word ptr [esi + 0x524]
00487f01 xor ebx, ebx
00487f03 cmp ax, bx
00487f06 push edi
00487f07 jle 0x487fcf
00487f0d cmp word ptr [esi + 0x4a8], bx
00487f14 jne 0x487fcf
00487f1a cmp word ptr [esi + 0x196], bx
00487f21 jne 0x487fcf
00487f27 movsx eax, ax
00487f2a cdq 
00487f2b mov ecx, 0xf
00487f30 idiv ecx
00487f32 test edx, edx
00487f34 jne 0x487fcf
00487f3a fst dword ptr [esp + 0x20]
00487f3e push 3
00487f40 fst dword ptr [esp + 0x28]
00487f44 lea edx, [esp + 0x24]
00487f48 fstp dword ptr [esp + 0x2c]
00487f4c push edx
00487f4d fld dword ptr [esi + 0xec]
00487f53 push 1
00487f55 fadd qword ptr [0x857b20]
00487f5b push 1
00487f5d push 0x96
00487f62 fstp qword ptr [esp + 0x2c]
00487f66 call 0x4099f0
00487f6b test eax, eax
00487f6d mov dword ptr [esp + 0x28], eax
00487f71 fild dword ptr [esp + 0x28]
00487f75 jge 0x487f7d
00487f77 fadd dword ptr [0x871554]
00487f7d fld dword ptr [esi + 0xf0]
00487f83 fadd qword ptr [0x857b20]
00487f89 faddp st(1)
00487f8b fstp dword ptr [esp + 0x24]
00487f8f fld dword ptr [esp + 0x24]
00487f93 fstp dword ptr [esp]
00487f96 push 0xc8
00487f9b call 0x4099f0
00487fa0 test eax, eax
00487fa2 mov dword ptr [esp + 0x2c], eax
00487fa6 fild dword ptr [esp + 0x2c]
00487faa jge 0x487fb2
00487fac fadd dword ptr [0x871554]
00487fb2 fsubr qword ptr [esp + 0x30]
00487fb6 mov ecx, esi
00487fb8 fstp dword ptr [esp + 0x28]
00487fbc fld dword ptr [esp + 0x28]
00487fc0 fstp dword ptr [esp]
00487fc3 push 0x4ec
00487fc8 call 0x46eb30
00487fcd fldz 
00487fcf .byte 0x66
RANGE 463ce0 463e40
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
00463d76 int3 
00463d77 int3 
00463d78 int3 
00463d79 int3 
00463d7a int3 
00463d7b int3 
00463d7c int3 
00463d7d int3 
00463d7e int3 
00463d7f int3 
00463d80 mov eax, dword ptr [ecx + 0x158]
00463d86 mov eax, dword ptr [eax + 0x4c]
00463d89 and eax, dword ptr [esp + 4]
00463d8d ret 4
00463d90 sub esp, 8
00463d93 mov edx, dword ptr [ecx + 0x168]
00463d99 fld dword ptr [edx + 0x530]
00463d9f mov al, byte ptr [ecx + 0x18c]
00463da5 test al, al
00463da7 push ebx
00463da8 push esi
00463da9 mov esi, dword ptr [ecx + 0x16c]
00463daf push edi
00463db0 mov edi, dword ptr [ecx + 0x170]
00463db6 fmul dword ptr [edi + 0x534]
00463dbc fstp dword ptr [esp + 0xc]
00463dc0 fld dword ptr [esp + 0xc]
00463dc4 fmul dword ptr [esi + 0x4b0]
00463dca fstp dword ptr [esp + 0xc]
00463dce jl 0x463dfb
00463dd0 cmp al, 0x20
00463dd2 jge 0x463dfb
00463dd4 movsx eax, al
00463dd7 movsx eax, byte ptr [eax + edx + 0x6a4]
00463ddf mov dword ptr [esp + 0x10], eax
00463de3 fild dword ptr [esp + 0x10]
00463de7 fdiv qword ptr [0x871520]
00463ded fadd qword ptr [0x8677c8]
00463df3 fmul dword ptr [esp + 0xc]
00463df7 fstp dword ptr [esp + 0xc]
00463dfb mov eax, dword ptr [ecx + 0x158]
00463e01 mov eax, dword ptr [eax + 0x50]
00463e04 mov ebx, eax
00463e06 and ebx, 0x1000
00463e0c je 0x463e1c
00463e0e fld dword ptr [edx + 0x544]
00463e14 fmul dword ptr [esp + 0xc]
00463e18 fstp dword ptr [esp + 0xc]
00463e1c test eax, 0x800
00463e21 je 0x463e31
00463e23 fld dword ptr [edx + 0x548]
00463e29 fmul dword ptr [esp + 0xc]
00463e2d fstp dword ptr [esp + 0xc]
00463e31 mov al, byte ptr [esi + 0x4ad]
00463e37 fld qword ptr [0x8579d8]
00463e3d test al, 1
RANGE 469ef0 469f40
00469ef0 movzx eax, word ptr [ecx + 0x13c]
00469ef7 cmp ax, 0x32
00469efb jl 0x469f09
00469efd cmp ax, 0x96
00469f01 jge 0x469f09
00469f03 mov eax, 1
00469f08 ret 
00469f09 xor eax, eax
00469f0b ret 
00469f0c int3 
00469f0d int3 
00469f0e int3 
00469f0f int3 
00469f10 movzx eax, word ptr [ecx + 0x13c]
00469f17 cmp ax, 0x96
00469f1b jl 0x469f29
00469f1d cmp ax, 0xa8
00469f21 jge 0x469f29
00469f23 mov eax, 1
00469f28 ret 
00469f29 xor eax, eax
00469f2b ret 
00469f2c int3 
00469f2d int3 
00469f2e int3 
00469f2f int3 
00469f30 movzx eax, word ptr [ecx + 0x13c]
00469f37 cmp ax, 0xc5
00469f3b jl 0x469f49
RANGE 4b02a9 4b03a5
004b02a9 mov eax, dword ptr [esi + 0x794]
004b02af test eax, eax
004b02b1 jbe 0x4b02bc
004b02b3 cmp eax, 3
004b02b6 jb 0x4b038a
004b02bc mov ebp, 2
004b02c1 cmp dword ptr [esi + 0x75c], ebp
004b02c7 je 0x4b038f
004b02cd cmp dword ptr [esi + 0x77c], 0
004b02d4 ja 0x4b038f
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
004b0303 mov ecx, esi
004b0305 call 0x463530
004b030a test al, al
004b030c je 0x4b09c4
004b0312 cmp word ptr [esi + 0x13c], di
004b0319 jne 0x4b0829
004b031f cmp dword ptr [esi + 0x758], 0
004b0326 jne 0x4b0829
004b032c movsx eax, byte ptr [esi + 0x104]
004b0333 mov ecx, dword ptr [esi + 0x754]
004b0339 imul ecx, eax
004b033c test ecx, ecx
004b033e jg 0x4b0351
004b0340 mov edx, dword ptr [esi + 0x774]
004b0346 imul edx, eax
004b0349 test edx, edx
004b034b jle 0x4b0829
004b0351 push 0x198
004b0356 mov ecx, esi
004b0358 call 0x489610
004b035d cmp bx, ax
004b0360 jg 0x4b0829
004b0366 mov eax, dword ptr [esi]
004b0368 fldz 
004b036a mov edx, dword ptr [eax + 8]
004b036d fstp dword ptr [esi + 0x12c]
004b0373 push 0x198
004b0378 mov ecx, esi
004b037a call edx
004b037c pop ebp
004b037d pop edi
004b037e mov ecx, esi
004b0380 pop esi
004b0381 pop ebx
004b0382 add esp, 8
004b0385 jmp 0x46cac0
004b038a mov ebp, 2
004b038f mov ecx, esi
004b0391 call 0x463530
004b0396 test al, al
004b0398 je 0x4b06ca
004b039e mov edi, 0xc8
RANGE 4b0a9e 4b0b75
004b0a9e mov eax, dword ptr [esi + 0x79c]
004b0aa4 test eax, eax
004b0aa6 jbe 0x4b0aad
004b0aa8 cmp eax, 3
004b0aab jb 0x4b0ac2
004b0aad cmp dword ptr [esi + 0x764], ebp
004b0ab3 je 0x4b0ac2
004b0ab5 cmp dword ptr [esi + 0x784], 0
004b0abc jbe 0x4ae8f9
004b0ac2 mov ecx, esi
004b0ac4 call 0x463530
004b0ac9 test al, al
004b0acb je 0x4b0c95
004b0ad1 cmp word ptr [esi + 0x13c], di
004b0ad8 jne 0x4b0b39
004b0ada cmp dword ptr [esi + 0x758], 0
004b0ae1 jne 0x4b0b39
004b0ae3 movsx eax, byte ptr [esi + 0x104]
004b0aea mov ecx, dword ptr [esi + 0x754]
004b0af0 imul ecx, eax
004b0af3 test ecx, ecx
004b0af5 jg 0x4b0b04
004b0af7 mov edx, dword ptr [esi + 0x774]
004b0afd imul edx, eax
004b0b00 test edx, edx
004b0b02 jle 0x4b0b39
004b0b04 push 0x1a2
004b0b09 mov ecx, esi
004b0b0b call 0x489610
004b0b10 cmp bx, ax
004b0b13 jg 0x4b0b39
004b0b15 mov eax, dword ptr [esi]
004b0b17 fldz 
004b0b19 mov edx, dword ptr [eax + 8]
004b0b1c fstp dword ptr [esi + 0x12c]
004b0b22 push 0x1a2
004b0b27 mov ecx, esi
004b0b29 call edx
004b0b2b pop ebp
004b0b2c pop edi
004b0b2d mov ecx, esi
004b0b2f pop esi
004b0b30 pop ebx
004b0b31 add esp, 8
004b0b34 jmp 0x46cac0
004b0b39 cmp word ptr [esi + 0x49e], di
004b0b40 jl 0x4ae8f9
004b0b46 movzx ecx, word ptr [esi + 0x13c]
004b0b4d cmp cx, 0x12b
004b0b52 jle 0x4b0b63
004b0b54 mov eax, dword ptr [esi + 0x190]
004b0b5a test eax, eax
004b0b5c je 0x4b0b63
004b0b5e cmp eax, 3
004b0b61 jne 0x4b0b6e
004b0b63 cmp cx, 0x12c
004b0b68 jge 0x4ae8f9
004b0b6e cmp dword ptr [esi + 0x758], 0