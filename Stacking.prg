Integer Tokens
Integer Blocks
Double TokenHeight
Double BlockHeight
Function main

Motor On
Power High
Speed 30
Accel 30, 30
SpeedS 500
AccelS 5000
Tool 1

Tokens = 2
Blocks = 2
TokenHeight = 6.0
BlockHeight = 6.0
Integer TokenID
Integer BlockID

Go Retract_Safe

For TokenID = Tokens To 0 Step -1
  Pick_Infeed_Block()
	Alignment_Token()
	Place_Tray_Token()
  
  Pick_Infeed_Block()
	Alignment_Block()
	Place_Tray_Block()
Next TokenID

Go Retract_Safe

Fend

Function Pick_Infeed_Block
	Double StackZ
	StackZ = (Blocks * BlockHeight) + (Tokens * TokenHeight)

	Print "Picking from Infeed. Tokens left = ", Tokens, " Blocks left = ", Blocks
	Go Infeed_Block +Z(StackZ + 50) CP
	Move Infeed_Block +Z(StackZ)
	On 8
	Wait .5
	Move Infeed_Block +X(-1) +Y(1) +Z(StackZ + 50)
Fend

Function Alignment_Token
	Print "Aligning Token. Token ID = ", Tokens
	Go Align_Token +Z(20) CP
	Move Align_Token
	Off 8
	Wait .2
	Move Align_Token +Z(5) CP
	Move Align_Token
	On 8
	Wait .5
	Move Align_Token +Z(20)
Fend

Function Alignment_Block
	Print "Aligning Block. Block ID = ", Blocks
	Go Align_Block +Z(20) CP
	Move Align_Block
	Off 8
	Wait .2
	Move Align_Block +Z(5) CP
	Move Align_Block
	On 8
	Wait .5
	Move Align_Block +Z(20)
Fend

Function Place_Tray_Token
	Print "Placing Token in Tray. Tray Position ID = ", Tokens
	Go Tray_Token +X(-.05 * Tokens) +Y((-30.0 * Tokens) + 60) +Z(20) CP
	Move Tray_Token +X(-.05 * Tokens) +Y((-30.0 * Tokens) + 60)
	Off 8
	Wait .5
	Move Tray_Token +X(-.05 * Tokens) +Y((-30.0 * Tokens) + 60) +Z(50)
	Tokens = Tokens - 1
Fend

Function Place_Tray_Block
	Print "Placing Block in Tray. Block Position ID = ", Blocks
	Go Tray_Block +X(-.05 * Blocks) +Y((-30.0 * Blocks) + 60) +Z(20) CP
	Move Tray_Block +X(-.05 * Blocks) +Y((-30.0 * Blocks) + 60)
	Off 8
	Wait .5
	Move Tray_Block +X(-.05 * Blocks) +Y((-30.0 * Blocks) + 60) +Z(50)
	Blocks = Blocks - 1
Fend

