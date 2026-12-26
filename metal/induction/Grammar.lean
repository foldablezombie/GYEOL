import Std

/- The units are words, each of which carries its leading space.
   No constraint on the words that a frame can hold is assumed. -/
inductive Term where
  | word (w : String)
  | pair (l r : Term)
  | call (l x r : Term)
  deriving Inhabited

def expand : Term → List String
  | .word w => [w]
  | .pair a b => expand a ++ expand b
  | .call a x b => expand a ++ expand x ++ expand b

def text (ts : List Term) : List String := ts.flatMap expand

-- A certificate of a left-to-right tiling. The next pass may use the
-- products of the previous one, including phrases as arguments.
inductive Pass : List Term → List Term → Prop where
  | done : Pass [] []
  | keep {xs ys} (a) : Pass xs ys → Pass (a :: xs) (a :: ys)
  | join {xs ys} (a b) : Pass xs ys → Pass (a :: b :: xs) (.pair a b :: ys)
  | fill {xs ys} (a x b) : Pass xs ys → Pass (a :: x :: b :: xs) (.call a x b :: ys)

theorem preserve {xs ys} (p : Pass xs ys) : text ys = text xs := by
  unfold text
  induction p <;> simp_all [expand, List.append_assoc]

inductive Entry where
  | value (t : Term)
  | frame (l r : Term) (aliases : Array Nat)
  deriving Inhabited

def valueAt (g : Array Entry) (s : String) : Option Term := do
  let .value t ← g[← s.toNat?]? | none
  return t

def parse (g : Array Entry) (row : List String) : Option Entry := do
  match row with
  | ["W", w] => return .value (.word w)
  | ["P", a, b] => return .value (.pair (← valueAt g a) (← valueAt g b))
  | "F" :: a :: b :: args =>
    guard (args.length ≤ 128)
    let mut ids := #[]
    for x in args do
      let _ ← valueAt g x
      let i ← x.toNat?
      guard (!ids.contains i)
      ids := ids.push i
    return .frame (← valueAt g a) (← valueAt g b) ids
  | _ => none

def check (g : Array Entry) (row : List String) : Option Bool := do
  let [f, a, expected] := row | none
  let .frame l r _ ← g[← f.toNat?]? | none
  let x ← valueAt g a
  return String.intercalate " " (expand (.call l x r)) == expected

def main (args : List String) : IO Unit := do
  let [grammar, cases] := args | throw (IO.userError "expected grammar and evidence")
  let mut g := #[]
  for row in ← IO.FS.lines grammar do
    let some e := parse g (row.splitOn "\t") | throw (IO.userError s!"invalid rule {g.size}")
    g := g.push e
  let rows ← IO.FS.lines cases
  for row in rows do
    unless check g (row.splitOn "\t") == some true do
      throw (IO.userError s!"expansion mismatch: {row}")
  IO.println s!"entries={g.size} witnesses={rows.size}"
