import Grammar

/- A score can select a word, a directed pair of words, or any
   nonnegative local weight. The sum covers one literal-free run.
   Reuse a summary for any number of occurrences of a production. -/
namespace Gyeol
abbrev Weight := Option String → String → Nat
structure Summary where
  first : String
  last : String
  inside : Nat

abbrev Acc := Option String × Nat

def step (w : Weight) (s : Acc) (x : String) : Acc :=
  (some x, s.2 + w s.1 x)

def emit (w : Weight) (s : Acc) (u : Summary) : Acc :=
  (some u.last, s.2 + w s.1 u.first + u.inside)

def join (w : Weight) (u v : Summary) : Summary :=
  ⟨u.first, v.last, u.inside + w (some u.last) v.first + v.inside⟩

theorem emit_join (w : Weight) (s : Acc) (u v : Summary) :
    emit w s (join w u v) = emit w (emit w s u) v := by
  simp [emit, join, Nat.add_assoc]

def summary (w : Weight) : Term → Summary
  | .word x => ⟨x, x, 0⟩
  | .pair a b => join w (summary w a) (summary w b)
  | .call a x b => join w (join w (summary w a) (summary w x)) (summary w b)

theorem emit_summary (w : Weight) (t : Term) (s : Acc) :
    emit w s (summary w t) = (expand t).foldl (step w) s := by
  induction t generalizing s <;>
    simp_all [summary, expand, List.foldl_append, emit_join]
  rfl

def scan (w : Weight) (ts : List Term) (s : Acc) : Acc :=
  ts.foldl (fun acc t => emit w acc (summary w t)) s

theorem exact_scan (w : Weight) (ts : List Term) (s : Acc) :
    scan w ts s = (text ts).foldl (step w) s := by
  unfold scan text
  induction ts generalizing s <;> simp_all [List.foldl_append, emit_summary]

theorem invariant (w : Weight) {xs ys : List Term} (p : Pass xs ys) (s : Acc) :
    scan w ys s = scan w xs s := by
  rw [exact_scan, preserve p, exact_scan]

def hits (a b : String) (prev : Option String) (x : String) : Nat :=
  if prev = some a ∧ x = b then 1 else 0

def countPair (a b : String) (ts : List Term) : Nat :=
  (scan (hits a b) ts (none, 0)).2

theorem pair_invariant (a b : String) {xs ys : List Term} (p : Pass xs ys) :
    countPair a b ys = countPair a b xs := by
  unfold countPair
  rw [invariant _ p]

example : countPair "magnetic" "field"
    [.call (.word "effect") (.pair (.word "magnetic") (.word "field")) (.word "on"),
     .word "magnetic", .word "field"] = 2 := by decide
#print axioms pair_invariant
end Gyeol
