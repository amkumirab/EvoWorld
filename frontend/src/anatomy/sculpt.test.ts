import { describe as suite, expect, it } from "vitest";
import { Box3 } from "three";
import { describe, type Form } from "./form";
import { release, sculpt } from "./sculpt";
import type { OrganismDetails } from "../types/evoworld";

const body: Form = {
  version: 1, seed: 26, shape: "oval_grazer", radius: 5, elongation: 1.15,
  jaw: .4, fin: .34, crest: .8, ocular: .3, shell: .6, mantle: .3, hue: 141, armor: .12,
};

suite("Anatomical reconstruction", () => {
  it("keeps unavailable legacy records distinct from expressed zero traits", () => {
    expect(describe({} as OrganismDetails)).toBeNull();
    const o = {
      phenotype: { body_shape: body.shape, body_radius: 5, elongation: 1.15,
        jaw_scale: .4, fin_scale: .34, sensory_crest_scale: .8, armor_reduction: .12 },
      appearance: { version: 1, cosmetic_seed: 26 }, genome: { pattern_hue: 141 },
      morphology: { enabled: true, phenotype: { ocular_crest: .3, chitin_shell: .6, thermal_mantle: .3 } },
    } as unknown as OrganismDetails;
    expect(describe(o)).toEqual(body);
    expect(describe(JSON.parse(JSON.stringify(o)))).toEqual(body);
  });
  it("changes geometry with inheritance and articulates without mutating its inputs", () => {
    const short = sculpt(Object.freeze(body)), long = sculpt({ ...body, elongation: 1.74, jaw: .9 });
    const still = new Box3().setFromObject(short.root);
    expect(new Box3().setFromObject(long.root).max.x).toBeGreaterThan(still.max.x);
    short.animate(.7, { alive: true, speed: .85, behavior: "consume", age: .43, health: 1 });
    expect(new Box3().setFromObject(short.root).equals(still)).toBe(false);
    expect(body.elongation).toBe(1.15);
    release(short.root);
    release(long.root);
  });
});
