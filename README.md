# One, Two, Tsum: hand gesture recognition

A school project (December 2021): a webcam program that recognizes the hand gestures of the game
"One, two, tsum" (*Ван, ту, цум*), a five-gesture variant of rock-paper-scissors.
It uses [MediaPipe Hands](https://developers.google.com/mediapipe) to detect 21 hand landmarks
in real time and simple geometric rules to classify the gesture.

## The game

Two players hide one hand behind their back, say "One, two, tsum" together, and on "tsum"
show one of five gestures:

| Gesture | Hand shape |
|---|---|
| Bird | the tips of the five fingers pressed together |
| Stone | a fist |
| Gun | a fist with the thumb and index finger extended |
| Table | fingers extended, palm facing down |
| Water | fingers extended, palm facing up |

Who wins: the bird drinks the water; the stone hits the bird; the gun pierces the stone and the
table and kills the bird; the stone and the gun sink in the water; the table floats on the water
and hits the bird. If both players show the same gesture, the round is replayed.

## How the recognition works

MediaPipe returns the positions of 21 landmarks of the hand (wrist, finger joints and fingertips).
Each gesture is detected with a simple rule on these points:

- **Stone:** the hand is compact. The radius of the smallest circle enclosing all landmarks is
  compared with the size of the palm (distance from the wrist to the base of the index finger).
- **Table and water:** all fingers are extended (each fingertip is above its lower joint).
  The position of the thumb relative to the little finger, combined with which hand is detected
  (left or right), tells whether the palm faces down (table) or up (water).

## Status

- [x] Stone
- [x] Table
- [x] Water
- [ ] Bird
- [ ] Gun
- [ ] Two-player game logic (deciding the winner)

## Running the program

```bash
pip install -r requirements.txt
python main.py
```

A window first shows the rules of the game (press any key to continue), then the webcam image
with the recognized gesture. Press `q` to quit.

## Repository structure

- `main.py`: the program
- `hands/`: photos of hand positions used to test the recognition
- `scheme.png`: the rules screen shown at start-up
- `plan.md`, `journal.md`: project plan and development log (in Russian)

## Context

Developed as a school project at Letovo School, Moscow (2021).
