/**
 * Registers 2-D SIMP topology optimisation (the `topopt` tool).
 */
import { createTopoptTool } from './lib/tool.js'

export const inject = ['tools']

export function apply(ctx) {
  ctx.effect(() => ctx.tools.register(createTopoptTool()))
}
