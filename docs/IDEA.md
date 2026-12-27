# The idea

## The problem

Speech models write common words well and rare names badly. "Coimbatore" becomes "Coimbatour",
"Kubernetes" becomes "Cuban eats". The model often heard the right sounds. It just prefers a
spelling that it saw more often in training.

The usual fix is hotword boosting. You give the decoder a list of names. While it writes text, extra
code watches what has been written so far, and when a name on the list has been started, that code
raises the score of the piece that would continue it.

This works, but the code lives in the decoding loop. Every app, phone and server that runs the model
has its own loop, and each one has to add the same feature again.

## The idea

A Parakeet decoder already contains a small memory (two LSTM layers) that reads every piece of text
as it is written, and a final layer that scores the next piece. That is all a hotword booster needs:
remember what was just written, and raise a few scores.

So we do not write code around the model. We make its tensors a little wider and fill the new space
with numbers that we calculate. The new units follow the names on the list. The old units keep their
old numbers and never see the new ones.

There is no training. The result is a normal ONNX file with the same nodes, inputs and outputs, and
any loop that reads the state size from the model can run it as it is.

There are two ways to fill the new space. One gives each step of each name its own memory unit, which
is small for short lists. The other remembers the last few pieces as random codes and compares them
with the names in the final layer, which keeps the memory the same size when the list grows.

## What works

- The compiled model gives the same scores as boosting in the loop, up to rounding.
- Many more names are spelled correctly, and ordinary speech is almost untouched.
- A list is compiled in seconds, on a laptop, without a GPU.

## What does not

- If the model gets the first piece of a name wrong, nothing is boosted. "Quen" never turns into
  "Qwen", because the two words start with different pieces.
- The boost is not taken back when a name is started but not finished, so a similar word can be
  pulled halfway towards a name.
- A strong boost can write the end of a name twice, as in "PostgreSQL SQL". An option also boosts "wait"
  inside a name, which stops this but can cut a name short.
- Another option adds each name with a small first letter, because the model often starts it that way, but
  this changes a few ordinary words.
- A longer list makes every decoder step slower.

## What comes next

A Core ML export for phones, smaller int8 files, a way to take the boost back when a match breaks, a
boost per name, and tests on real recordings of many speakers.
