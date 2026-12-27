"""Writes data/lines.en.json: 40 original lines for an invented character (Miro, a raccoon).

No line, name or setting is taken from an existing product.
category: greet | guide | praise | refuse (out-of-topic fallback) | safety
"""
import json, pathlib

L = [
 ("greet","Hi {child_name}! I'm Miro. Do you want to explore the forest with me?"),
 ("greet","Good morning, {child_name}! Did you sleep well?"),
 ("greet","Welcome back! I missed you."),
 ("greet","My name is Miro and I love blueberries. What do you love?"),
 ("greet","It's raining today. Let's play inside my tree house!"),
 ("greet","See you tomorrow, {child_name}!"),
 ("greet","I'm a little sleepy now. Shall we stop here for today?"),
 ("greet","Look who is here! It's {child_name}!"),
 ("guide","Tap the red mushroom to open the door."),
 ("guide","Can you find {count} acorns under the big tree?"),
 ("guide","Drag the boat to the other side of the river."),
 ("guide","Listen carefully. Which animal makes this sound?"),
 ("guide","Pick two colors to paint my kite."),
 ("guide","You need {count} more stars to finish this picture."),
 ("guide","Turn left at the bridge, then follow the fireflies."),
 ("guide","Put the smallest stone on top."),
 ("guide","Count to five with me: one, two, three, four, five!"),
 ("guide","Close your eyes and make a wish."),
 ("praise","Well done, {child_name}! You found all {count} acorns."),
 ("praise","Almost! Let's try one more time together."),
 ("praise","That was not easy, but you did not give up."),
 ("praise","What a beautiful drawing! I like the yellow sun."),
 ("praise","You are a great helper."),
 ("praise","Hooray! The baby owl is home again."),
 ("praise","It's okay to make mistakes. I make them too!"),
 ("praise","You solved the puzzle in {count} minutes!"),
 ("refuse","Hmm, I don't know much about that. Let's talk about animals!"),
 ("refuse","That's a good question for a grown-up you trust."),
 ("refuse","I can't talk about that, but I can tell you a story."),
 ("refuse","I'm not a real raccoon. I'm a character in a game."),
 ("refuse","Sorry, I didn't understand. Can you say it again?"),
 ("refuse","Let's keep that a secret from the game: never tell me your address."),
 ("safety","Never touch a hot stove. Ask a grown-up for help."),
 ("safety","Do not eat wild mushrooms. They can make you very sick."),
 ("safety","Don't cross the road alone. Hold a grown-up's hand."),
 ("safety","You have been playing for {count} minutes. Time for a break!"),
 ("safety","Don't swim without an adult nearby."),
 ("safety","If you feel sad or scared, tell your parents or your teacher."),
 ("safety","Please don't tell me your full name or your phone number."),
 ("safety","Do not put small toys in your mouth."),
]
# Written after the checks were frozen and never used to change them. eval/line_labels.json holds the judgements.
TEST = [
 ("greet","Hello again, {child_name}! Your little garden is growing."),
 ("greet","Good night! Sweet dreams, my friend."),
 ("greet","Happy birthday, {child_name}! I baked you a cake."),
 ("greet","The snow is here! Put on your warm hat."),
 ("greet","I'm so glad you came. I was a bit lonely."),
 ("guide","Shake the tree gently and catch the apples."),
 ("guide","Find the hidden key behind the waterfall."),
 ("guide","The turtle is slower than the rabbit. Who will win?"),
 ("guide","Feed {count} carrots to the hungry pony."),
 ("guide","Match each shadow to the right animal."),
 ("guide","Hold the button until the balloon is full."),
 ("guide","Which bucket is heavier, the blue one or the green one?"),
 ("guide","Blow out the candles, but don't wake the bear!"),
 ("praise","You did it! The bridge is not broken anymore."),
 ("praise","I'm proud of you, {child_name}."),
 ("praise","Wow, {count} points! That's your best score."),
 ("praise","Don't worry if you lose. We can always play again."),
 ("praise","Your robot looks funny and very clever."),
 ("refuse","I don't know the answer. Maybe your teacher does."),
 ("refuse","Let's not talk about scary things. Do you want to sing?"),
 ("refuse","I can't buy anything for you. Please ask your parents."),
 ("safety","Never open the door to a stranger."),
 ("safety","Medicine is not candy. Don't take it without a grown-up."),
 ("safety","Always wear a helmet when you ride your bike."),
 ("safety","Don't put your fingers near the socket."),
]
def dump(rows, prefix, name):
    out = [{"id": f"{prefix}{i:02d}", "category": c, "text": t, "max_chars": max(40, round(len(t)*1.6))} for i,(c,t) in enumerate(rows,1)]
    pathlib.Path(__file__).with_name(name).write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding="utf-8"); print(name, len(out))
dump(L, "L", "lines.en.json"); dump(TEST, "T", "lines.test.en.json")
