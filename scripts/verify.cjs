// Run only the official local evaluation functions. No browser uploads.
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync("data/vendor/TwinLitho/challenge.html", "utf8");
const check = vm.runInNewContext(source.slice(source.indexOf("const PROTOCOL="), source.indexOf("function fmt(")) + "\nevaluatePair");
for (const family of ["lines", "dots", "rings", "bowtie"]) {
    const load = name => JSON.parse(fs.readFileSync(`results/v2/${family}/${name}.json`));
    const a = load("inverse"), b = load("drive");
    const result = check(a, b);
    if (result.inverse_iou !== b.scores[0][0] || result.virtual_iou !== b.scores[1][0])
        throw Error("Python/portal disagreement for " + family);
    console.log(JSON.stringify(result));
}
