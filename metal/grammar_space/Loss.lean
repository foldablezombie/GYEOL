import Transitions
namespace Gyeol

/- Literal bytes separate contiguous runs. AA7 drops all such bytes but records
   one boundary flag on the following grammar call, if one exists. -/
inductive Atom where
  | literal (b : UInt8)
  | rule (t : Term)

def loss : Bool → List Atom → List (Bool × Term)
  | _, [] => []
  | _, .literal _ :: xs => loss true xs
  | gap, .rule t :: xs => (gap, t) :: loss false xs

def reset (s : Acc) : Acc := (none, s.2)
def fullCount (w : Weight) : Acc → List Atom → Nat
  | s, [] => s.2
  | s, .literal _ :: xs => fullCount w (reset s) xs
  | s, .rule t :: xs => fullCount w ((expand t).foldl (step w) s) xs

def savedCount (w : Weight) : Acc → List (Bool × Term) → Nat
  | s, [] => s.2
  | s, (gap,t) :: xs =>
    savedCount w (emit w (if gap then reset s else s) (summary w t)) xs

theorem exact_loss (w : Weight) (xs : List Atom) (s : Acc) (gap : Bool) :
    savedCount w s (loss gap xs) =
      fullCount w (if gap then reset s else s) xs := by
  induction xs generalizing gap s with
  | nil => cases gap <;> rfl
  | cons a xs ih =>
    cases a with
    | literal _ =>
      rw [loss, ih]
      cases gap <;> rfl
    | rule t =>
      rw [loss, savedCount, ih, emit_summary]
      rfl

theorem retained (w : Weight) (xs : List Atom) :
    savedCount w (none,0) (loss false xs) = fullCount w (none,0) xs :=
  exact_loss w xs (none,0) false

theorem retained_pair (a b : String) (xs : List Atom) :
    savedCount (hits a b) (none,0) (loss false xs) =
      fullCount (hits a b) (none,0) xs := retained _ xs

theorem genuinely_lossy : ¬ (∀ x y, loss false x = loss false y → x = y) := by
  intro h
  have bad : [Atom.literal 42] = [] := h _ _ (by rfl)
  contradiction

-- Simply dropping all literals without the boundary flag creates a false edge.
example : fullCount (hits "X" "Y") (none,0)
    [.rule (.word "X"), .literal 44, .rule (.word "Y")] = 0 ∧
    savedCount (hits "X" "Y") (none,0)
    [(false,.word "X"), (false,.word "Y")] = 1 := by decide
#print axioms retained_pair
#print axioms genuinely_lossy
end Gyeol
