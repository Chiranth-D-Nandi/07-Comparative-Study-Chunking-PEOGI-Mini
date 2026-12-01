"""Build the hand-authored synthetic software fixture, never a research dataset."""
import json
from pathlib import Path

TOPICS = [
    ("library", "Library policy", [
        "The campus library opens at eight in the morning on weekdays.",
        "Undergraduate students may borrow six books for fourteen days.",
        "Students can renew a loan twice when no other reader has reserved the book.",
        "Reference books remain inside the library and cannot be borrowed overnight.",
        "The quiet reading room is on the second floor beside the history collection.",
        "Group discussions are permitted only in the meeting rooms on the ground floor.",
        "A lost library card must be reported at the circulation desk before a replacement is issued.",
        "Digital journals are available through the campus network using a student account.",
        "The library keeps returned books on a separate trolley until staff finish checking their condition.",
        "Students with outstanding fines may read in the building but cannot take new books home.",
        "The weekend schedule differs from the weekday schedule during examination periods.",
        "A booking is required for a meeting room and each booking lasts at most two hours."
    ], [
        ("How many books may an undergraduate borrow?", "Undergraduate students may borrow six books for fourteen days."),
        ("Where is the quiet reading room?", "The quiet reading room is on the second floor beside the history collection."),
        ("Can a student take reference books home overnight?", "Reference books remain inside the library and cannot be borrowed overnight.")]),
    ("battery", "Battery experiment", [
        "The laboratory compared rechargeable cells using an identical charging procedure.",
        "Each battery was charged at a constant current of two amperes.",
        "The chamber temperature remained at twenty five degrees Celsius during each trial.",
        "Researchers stopped discharge when the cell voltage reached three volts.",
        "The team recorded the voltage every ten seconds using a calibrated meter.",
        "Before each experiment the cells rested for thirty minutes on an insulated tray.",
        "The control group used fresh cells from the same manufacturing batch.",
        "A separate experiment varied temperature while keeping the discharge current constant.",
        "Data from cells with visible damage were excluded before the trial started.",
        "All measurements were stored with the cell identifier and the instrument calibration date.",
        "Researchers repeated the procedure on three separate days to check instrument stability.",
        "The report distinguishes measured capacity from the nominal capacity printed on the label."
    ], [
        ("What current was used to charge each battery?", "Each battery was charged at a constant current of two amperes."),
        ("At what voltage did discharge stop?", "Researchers stopped discharge when the cell voltage reached three volts."),
        ("How often was the voltage recorded?", "The team recorded the voltage every ten seconds using a calibrated meter.")]),
    ("water", "Water treatment", [
        "The treatment plant receives raw water from a reservoir north of the town.",
        "Coagulation removes suspended particles before the water enters the sand filters.",
        "The sand filters are inspected every Monday by the maintenance team.",
        "The final disinfection stage uses ultraviolet light instead of adding chlorine.",
        "A sensor measures turbidity at the inlet and outlet of each filter.",
        "Operators divert water to a holding tank when the outlet turbidity exceeds the operating threshold.",
        "The holding tank prevents water from entering the distribution network before the next inspection.",
        "Reservoir water quality changes after heavy rain because surface runoff carries extra sediment.",
        "Maintenance staff record filter cleaning times in a log kept beside the control room.",
        "A backup pump can supply the filters while the primary pump is being repaired.",
        "The annual report describes plant capacity and seasonal changes in household demand.",
        "Water samples for laboratory analysis are collected in sterile containers at the final outlet."
    ], [
        ("What disinfection method does the plant use?", "The final disinfection stage uses ultraviolet light instead of adding chlorine."),
        ("When are the sand filters inspected?", "The sand filters are inspected every Monday by the maintenance team."),
        ("What happens before water enters the sand filters?", "Coagulation removes suspended particles before the water enters the sand filters.")]),
    ("rail", "Rail service", [
        "The regional railway connects the coastal terminal to the inland university town.",
        "The first train leaves the coastal terminal at six thirty in the morning.",
        "Passengers must cancel reserved tickets at least four hours before departure to receive a refund.",
        "Bicycles are allowed only in the rear carriage during off peak services.",
        "Children below five years travel free when they do not occupy a separate seat.",
        "The station information desk provides printed maps of connecting bus routes.",
        "A passenger who loses a ticket must show identification at the booking office.",
        "Train frequency increases on weekday mornings when students travel to the university.",
        "Maintenance work can change platform assignments and the public address system announces those changes.",
        "The railway recommends arriving early when travelling with bulky luggage.",
        "Reserved seating is available in the middle carriages and the conductor checks reservations after departure.",
        "The timetable lists arrival and departure times separately for each intermediate station."
    ], [
        ("When does the first train leave the coastal terminal?", "The first train leaves the coastal terminal at six thirty in the morning."),
        ("Which carriage permits bicycles?", "Bicycles are allowed only in the rear carriage during off peak services."),
        ("How early must a reserved ticket be cancelled for a refund?", "Passengers must cancel reserved tickets at least four hours before departure to receive a refund.")]),
    ("garden", "Campus garden", [
        "The campus garden maintains separate beds for vegetables and native flowering plants.",
        "The irrigation controller waters the vegetable beds at five in the morning.",
        "Gardeners add compost to the soil at the beginning of each planting season.",
        "Rainwater is stored in a covered tank with a capacity of three thousand litres.",
        "The native plant section receives no artificial fertilizer during the observation period.",
        "Volunteers record plant height every Friday using the same measuring scale.",
        "A shaded nursery protects newly planted seedlings until their roots become established.",
        "Paths between the beds allow volunteers to inspect plants without compacting the growing soil.",
        "The compost area accepts leaves and vegetable waste but excludes plastic packaging.",
        "A mesh fence surrounds the vegetable beds to reduce damage from small animals.",
        "The garden coordinator stores observation sheets in the greenhouse office.",
        "The planting calendar follows the local rainy season rather than the academic examination schedule."
    ], [
        ("When are vegetable beds watered?", "The irrigation controller waters the vegetable beds at five in the morning."),
        ("What is the rainwater tank capacity?", "Rainwater is stored in a covered tank with a capacity of three thousand litres."),
        ("When do volunteers measure plant height?", "Volunteers record plant height every Friday using the same measuring scale.")]),
    ("network", "Campus network", [
        "The campus network provides wireless access in classrooms and student residences.",
        "Guest wireless passwords expire after twenty four hours.",
        "The network team performs scheduled maintenance on Sunday between two and four in the morning.",
        "Students must use their university account to access the research computing cluster.",
        "The help desk assigns each reported network fault a unique tracking number.",
        "Wired connections remain available in the computer laboratory when wireless equipment is being replaced.",
        "The network monitoring system measures link availability without recording the contents of private messages.",
        "A separate administrative network connects finance offices to the central record system.",
        "Visitors can request temporary access from reception after showing a valid identity document.",
        "Network equipment in each building connects to the data centre through fibre optic cables.",
        "The support team publishes service notices before planned interruptions whenever the schedule is known.",
        "Emergency repairs may occur outside the regular maintenance window to restore essential connectivity."
    ], [
        ("How long does a guest wireless password remain valid?", "Guest wireless passwords expire after twenty four hours."),
        ("When is scheduled network maintenance?", "The network team performs scheduled maintenance on Sunday between two and four in the morning."),
        ("What account is needed for the research computing cluster?", "Students must use their university account to access the research computing cluster.")])
]


def main():
    documents, queries = [], []
    for doc_id, title, sentences, examples in TOPICS:
        text = " ".join(sentences[:6]) + "\n\n" + " ".join(sentences[6:])
        documents.append({"id": doc_id, "title": title, "text": text})
        for question, support in examples:
            start = text.index(support)
            queries.append({"id": f"q{len(queries)+1}", "type": "factual", "text": question,
                            "evidence": [[{"doc_id": doc_id, "start": start,
                                           "end": start + len(support), "text": support}]]})
    result = {"name": "Hand-authored campus and laboratory demonstration", "kind": "synthetic_demo",
              "label_note": "Synthetic, author-written queries and sentence evidence for software demonstration only.",
              "documents": documents, "queries": queries}
    path = Path(__file__).resolve().parents[1] / "data/demo.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
