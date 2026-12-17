// Verify any v2 export directory against the official challenge.html evaluatePair implementation.
const fs = require("node:fs");
const vm = require("node:vm");
const dir = process.argv[2] || "results/v2_qao";
const source = fs.readFileSync("data/vendor/TwinLitho/challenge.html", "utf8");
const check = vm.runInNewContext(
    source.slice(source.indexOf("const PROTOCOL="), source.indexOf("function fmt(")) + "\nevaluatePair"
);
let sumP = 0, sumV = 0;
for (const family of ["lines", "dots", "rings", "bowtie"]) {
    const load = name => JSON.parse(fs.readFileSync(`${dir}/${family}/${name}.json`, "utf8"));
    const a = load("inverse"), b = load("drive");
    const result = check(a, b);
    if (Math.abs(result.inverse_iou - b.scores[0][0]) > 1e-12 || Math.abs(result.virtual_iou - b.scores[1][0]) > 1e-12)
        throw Error(`Python/portal disagreement for ${family}: ${JSON.stringify(result)}`);
    sumP += result.inverse_iou;
    sumV += result.virtual_iou;
    console.log(JSON.stringify(result));
}
console.log(JSON.stringify({ dir, mean_inverse_iou: sumP / 4, mean_virtual_iou: sumV / 4, verified: true }));
