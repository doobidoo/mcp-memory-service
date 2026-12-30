------------------------------- MODULE Delta --------------------------------
EXTENDS Naturals
CONSTANT Fault
VARIABLES seen, create, tomb, status, deletedAt

\* One hash. 1 and 2 are deletes, 3..10 are competing creates or updates.
\* 0 means no event. All logical counters are zero. Only 2 and 4 tie.
Events == 1..10
Deletes == {1, 2}
Writes == Events \ Deletes
Clock(e) == IF e = 0 THEN 0 ELSE <<10,20,5,20,25,30,35,40,45,50>>[e]
Stamp(d) == IF d = 1 THEN 101 ELSE IF d = 2 THEN 202 ELSE 0
Id(d) == IF d = 1 THEN "d1" ELSE "bl-d2"
Kind(c) == CASE c \in {3,5} -> "legacy"
             [] c \in {8,9} -> "empty"
             [] OTHER -> "named"
Ref(c) == CASE c = 6 -> "d1" [] c = 4 -> "bl-d2" [] OTHER -> "d2"
\* A unique (physical, logical, agent) anchor is encoded by its delete number.
Anchor(c) == IF c \in {7,10} THEN 2 ELSE 0
Names(c,d,s) == Ref(c) = Id(d)
              \/ (Fault # "NoAnchor" /\ Anchor(c) = d)
              \/ Fault = "AnyDelete"
              \/ (Fault = "StaleDelete" /\ c = 6 /\ 1 \in s)
Later(c,d) == Clock(c) > Clock(d)
              \/ (Fault = "AllowTie" /\ Clock(c) = Clock(d))
Decide(c,d,s) ==
    CASE c = 0 -> IF d = 0 THEN "ABSENT" ELSE "DEAD"
      [] d = 0 -> "LIVE"
      [] OTHER ->
          IF Later(c,d) /\
             CASE Kind(c) = "legacy" -> TRUE
               [] Kind(c) = "empty" -> Fault = "EmptyIsLegacy"
               [] OTHER -> Names(c,d,s)
          THEN "LIVE" ELSE "DEAD"

Init == /\ seen = {} /\ create = 0 /\ tomb = 0
        /\ status = "ABSENT" /\ deletedAt = 0
Deliver(e) ==
    /\ seen' = seen \cup {e}
    /\ create' = IF e \in Writes /\ (Clock(e) > Clock(create) \/ Fault = "LastWrite")
                 THEN e ELSE create
    /\ tomb' = IF e \in Deletes /\ Clock(e) > Clock(tomb) THEN e ELSE tomb
    /\ status' = Decide(create', tomb', seen')
    /\ deletedAt' = IF status' = "DEAD" THEN Stamp(tomb') ELSE 0
Next == \E e \in Events : Deliver(e)

\* Independent set oracle. Within each kind, event numbers follow clock order.
\* Membership table lists exactly which writes may restore after each delete.
MaxId(s) == CHOOSE i \in s \cup {0} : \A j \in s : i >= j
BestWrite == MaxId(seen \cap Writes)
BestDelete == MaxId(seen \cap Deletes)
Permitted(d) == CASE d = 0 -> Writes
                  [] d = 1 -> {5,6}
                  [] d = 2 -> {5,7,10}
Expected == IF seen = {} THEN "ABSENT"
            ELSE IF BestWrite \in Permitted(BestDelete) THEN "LIVE" ELSE "DEAD"
OrderIndependent == create = BestWrite /\ tomb = BestDelete
CorrectStatus == status = Expected
CorrectTimestamp == deletedAt = (IF Expected = "DEAD" THEN Stamp(BestDelete) ELSE 0)
=============================================================================
