# The live demo, step by step

About three minutes. Start the server and leave the page open.

    python -m analysis_tool.server          then open http://localhost:8000/viewer

On a Mac a double click on `start_viewer.command` does the same.

1. **A sound of our own synth.** Click "soft low saw" in the list on the
   left. Press space to play the target. Click "CMA-ES, warm start" under
   it, in the block "our final method", and press `b` to play the match. The two spectrograms are the same,
   and the table on the right shows the settings found next to the true
   ones.
2. **A recorded note.** Click "reed instrument, D4", then "CMA-ES, cold
   start" under it. Play both. Press `o` for the overlay: white is where target and
   match agree, blue is what only the recording has. The match is in tune,
   and the blue parts are what the synth can not make. Press `o` again to
   leave the overlay.
3. **A sound of the paper.** Click "paper sound 7". Under "published by the
   paper" click "NSGA-III" and play it. Then, under "on our FM synth",
   click "CMA-ES, warm start" and play it. Both sound like the target. Ours
   used 10000 renders, theirs about 23000.
4. **A live search.** Go back to "soft low saw". On the right, open "run a
   new search on this sound", set "renders per search" to 2000 and click
   the button "CMA-ES, warm start". The loss graph at the top right falls
   while the search runs, and the match can be played at any time. It takes
   well under a minute.

Good to know:

- Every live search uses a new random seed, so it does not land on the
  saved result.
- A live search that runs to the end is saved into `runs/` and shows up as
  "new ..." under its target. `git status` lists what it added. To put the
  repo back, run `git checkout runs/results.json` and delete the new wav
  files that `git status` lists.
- If the server does not start, the slides have screenshots of steps 2 and
  3.
