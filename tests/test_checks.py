import pytest
from voiceloc import placeholders as ph
from voiceloc.checks import check_text, numbers

@pytest.mark.parametrize("src,tgt,lang,want", [
 ("Hi {child_name}!","Chào {child_name}!","vi",[]),
 ("Hi {child_name}!","Chào bạn!","vi",["placeholder"]),
 ("Hi {child_name}!","Salut {nom_enfant}!","fr",["placeholder"]),
 ("I have three boats.","J'ai trois bateaux.","fr",[]),
 ("I have three boats.","J'ai 3 bateaux.","fr",[]),
 ("I have three boats.","Tengo cuatro barcos.","es",["number"]),
 ("I'm Miro.","Ich bin Miro.","de",[]),
 ("I'm Miro.","Je suis Miroir.","fr",["name"]),
 ("Do you want to play?","Voulez-vous jouer ?","fr",["formal"]),
 ("Do you want to play?","Willst du spielen?","de",[]),
 ("Do you want to play?","Möchten Sie spielen?","de",["formal"]),
 ("She is here.","Sie ist hier.","de",[]),
 ("Pick up the stone.","Pick up the stone.","es",["untranslated"]),
 ("Play","","vi",["empty"]),
 ("The game ends.","El juego va a morir.","es",["blocked_word"]),
 ("Goodbye wine-red kite.","Tạm biệt.","vi",[]),
])
def test_check(src,tgt,lang,want): assert check_text(src,tgt,lang)==want

def test_length(): assert check_text("Hi","Xin chào bạn nhỏ","vi",max_chars=5)==["too_long"]
def test_substring_is_not_blocked(): assert check_text("Come","Viens devinette","fr")==[]
def test_vi_numbers(): assert dict(numbers("hai mươi mốt quả và 5 lá","vi"))=={21:1,5:1}
@pytest.mark.parametrize("how",["raw","tag","natural"])
def test_roundtrip(how):
    s="Hi {child_name}, find {count} acorns, {child_name}!"
    assert ph.restore(*ph.protect(s,how))==s
@pytest.mark.parametrize("t,want",[("Nó xảy ra hai năm trước.",{2:1}),("tròn năm năm học",{5:1}),("Tìm năm quả sồi",{5:1}),
  ("Năm sau nhé",{}),("ngày 30 tháng Tám",{30:1}),("sau 5 năm ở tù",{5:1}),("một, hai, ba, bốn, năm!",{2:1,3:1,4:1,5:1})])
def test_vi_nam_is_five_or_year(t,want): assert dict(numbers(t,"vi"))==want
def test_sentences_are_translated_one_by_one():
    from voiceloc.pipeline import translate_lines
    class Drops:  # a model that, like NLLB, only returns the last sentence it is given
        def translate(self, x, src, tgt): return [t.split("! ")[-1] for t in x]
    L=[{"text":"Hi {child_name}! I'm Miro."}]
    assert translate_lines(Drops(),L,"fr",split=False)==["I'm Miro."]
    assert translate_lines(Drops(),L,"fr")==["Hi {child_name}! I'm Miro."]
def test_mangled_placeholder_is_flagged_not_a_crash():
    from voiceloc.pipeline import fill
    assert fill("Hallo {Child_name}, {count}") == "Hallo {Child_name}, 17"
    assert check_text("Hi {child_name}!","Hallo {Child_name}!","de")==["placeholder"]
@pytest.mark.parametrize("src,tgt,lang,bad",[("Look!","Regardez !","fr",True),("Go home.","Rentre chez toi.","fr",False),
 ("You solved it!","Sie haben es gelöst!","de",True),("They are here.","Sie sind hier.","de",False),
 ("What do you love?","Cô thích cái gì?","vi",True),("Ask your teacher.","Hỏi cô giáo nhé.","vi",False)])
def test_address(src,tgt,lang,bad): assert ("formal" in check_text(src,tgt,lang))==bad
