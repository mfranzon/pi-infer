# Qwen4-35B-A3B chatting on four Raspberry Pi 5 (4 GB) with pi-infer
# Requires pim-serve running on the four Pis (rank 0 on pi1, 192.168.2.11:9990)
# Record:  vhs demo/chat.tape   (from ~/idee/pi-infer-q2)

Output demo/qwen4-4pi-chat.mp4
Output demo/qwen4-4pi-chat.gif

Set Shell zsh
Set FontSize 16
Set Width 1400
Set Height 800
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 40ms

Hide
Type "setopt interactive_comments; cd ~/idee/pi-infer-q2 && clear" Enter
Sleep 500ms
Show

Type "# Qwen4-35B-A3B (2-bit experts) split across 4x Raspberry Pi 5 4GB, gigabit Ethernet, pi-infer" Enter
Sleep 1s
Type "demo/status.sh" Enter
Wait+Screen@20s /pi4  rank 3/
Sleep 3s

Type "python3 demo/chat.py" Enter
Wait /you>/
Sleep 500ms

Type "Hi! Who are you, in one sentence?"
Sleep 500ms
Enter
Wait+Screen@120s /tok\/s[\s\S]*you>/
Sleep 2s

Type "What is the capital of Italy, and what is 17 times 23?"
Sleep 500ms
Enter
Wait+Screen@120s /tok\/s[\s\S]*tok\/s[\s\S]*you>/
Sleep 2s

Type "Write a haiku about four Raspberry Pis thinking together."
Sleep 500ms
Enter
Wait+Screen@120s /tok\/s[\s\S]*tok\/s[\s\S]*tok\/s[\s\S]*you>/
Sleep 4s
