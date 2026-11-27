verse = "If you can keep your head when all about you\nAre losing theirs and blaming it on you,\nIf you can trust yourself when all men doubt you,\nBut make allowance for their doubting too;\nIf you can wait and not be tired by waiting,\nOr being lied about, don`t deal in lies,\nOr being hated, don`t give way to hating,\nAnd yet don`t look too good, nor talk too wise:"

searching_text = input("검색하고자하는 단어를 입력하세요: ")
print("검색 단어는 " + '"' + searching_text + '"')

print(f"문장 내 검색된 횟수는 총 {verse.count(searching_text)}회 입니다.")

fixed_verse = verse.replace(searching_text, searching_text.upper())

print("변경된 문장은 다음과 같습니다.")
print("-" * 30)

print()
print(fixed_verse)