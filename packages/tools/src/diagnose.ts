import { z } from "zod";
import { calledOf, readyModel, tool } from "./doctor";
import { modelName } from "./examine";
import { layerNumber, layerNumbers, lineFromOne } from "./layers";

export const diagnose = tool({
  name: "diagnose",
  title: "What a model knows",
  description: [
    "Test what a model knows of the person's facts: the knowledge graph, each fact asked and its answer held against the list.",
    'Give `model`. Back comes the reading that stands, of the model as it is: `counts`, and each edge with what the model answers (`said`, its own words) and how sure it is, what the fact says, whether the person confirmed it, how other ways of asking agree, and the layers an edit would try (layers count from 1, as the window counts them). `state` ("verified", "contradicted", "unknown" or "disputed") gives those edges only.',
    "Where there is none, or with `again: true`, it starts the reading, a job of about a minute: `job` with `wait`, then `diagnose` again. `second_opinion: true` asks a second model too (about 1 GB, fetched the first time), `trace` is how many of the worst wrong answers to trace (0 to 10, 3 by default), and `sure` the probability from which an answer counts as sure (0.3 by default).",
    "Only a fact the person confirmed makes an edge verified or contradicted. An unconfirmed fact and the second model are opinions. It changes nothing.",
  ].join(" "),
  input: z.strictObject({
    model: modelName,
    state: z.enum(["verified", "contradicted", "unknown", "disputed"]).optional(),
    again: z.literal(true).optional(),
    second_opinion: z.boolean().optional(),
    trace: z.number().int().min(0).max(10).optional(),
    sure: z.number().min(0.05).max(0.95).optional(),
  }),
  onlyLooks: true,
  async run(doctor, caller, input) {
    const model = await readyModel(doctor, caller, input.model);
    if ("why" in model) return model;
    const found = input.again ? null : await doctor.records.graph(caller.person, model.id);
    // The reading that stands: of the model as it is. One of it as it was is read again.
    if (found?.current) {
      const edges = found.edges.filter((edge) => !input.state || edge.state === input.state);
      return {
        model: calledOf(model),
        read: true as const,
        read_at: new Date(found.readAt).toISOString(),
        sure_from: found.sure,
        second_model: found.second,
        counts: found.counts,
        edges: edges.map((edge) => ({
          subject: edge.subject,
          relation: edge.relation,
          prompt: edge.prompt,
          state: edge.state,
          why: edge.why,
          // The model's own words, to be quoted.
          said: edge.said,
          sure: edge.probability,
          the_fact_list_says: edge.expected,
          confirmed: edge.checked,
          second_opinion: edge.secondOpinion,
          other_ways_of_asking_agree: `${edge.rewordingsAgree} of ${edge.rewordings}`,
          settles_after_layer:
            edge.settlesAfterLayer === null ? null : layerNumber(edge.settlesAfterLayer),
          layers_an_edit_would_try: layerNumbers(edge.livesIn),
          ...(model.layers ? { of_layers: model.layers } : {}),
        })),
      };
    }

    const no = (why: string) => ({
      model: calledOf(model),
      read: false as const,
      started: false as const,
      why,
    });
    if (model.work)
      return no(`The model is being looked at already: ${lineFromOne(model.work.line)}`);
    const facts = await doctor.records.facts(caller.person);
    if (facts.length === 0) {
      return no(
        "The person's fact list is empty. It begins with what they say: when they state facts to you, write them down with `facts` and `say`. Facts of your own go in with `facts` and `add`, as your opinion until the person confirms them.",
      );
    }
    const started = await doctor.jobs.diagnose(caller.person, model.id, {
      second: input.second_opinion ?? false,
      trace: input.trace ?? 3,
      ...(input.sure === undefined ? {} : { sure: input.sure }),
    });
    if (!started) return no("The model is being looked at already. Ask `job` how that stands.");
    return {
      model: calledOf(model),
      read: false as const,
      started: true as const,
      facts: facts.length,
      confirmed: facts.filter((fact) => fact.checked).length,
      next: "It takes about a minute. Ask `job` with `wait` how it stands, then `diagnose` again to read it.",
    };
  },
});
