"""The fostering screen (RESULTS.md, section 6): the verdict, with the tests
of the giving screen (H1 children, H2 coexistence).

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.fostering_screen
"""

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import giving_screen

REFERENCE = ("foster_reference", "DEPENDENTS_MAIN")
ARMS = (("foster", "FOSTER"), ("foster_local", "FOSTER_LOCAL"), ("foster_any", "FOSTER_ANY"), ("foster_give", "FOSTER_GIVE"))

if __name__ == "__main__":
    giving_screen.main(REFERENCE, ARMS, "fostering_screen")
