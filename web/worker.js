// Makes the pictures of the tiles of the place it is named after, and what they
// are painted with, for crates/flight-cockpit/src/builders.rs.
import load, { paint, photograph, prepare } from "./flight-app.js";

const loaded = load();
const ready = loaded.then(() => prepare(self.name));

self.onmessage = async ({ data: order }) => {
	try {
		// Only the tiles are of the place.
		await (order.length === 3 ? ready : loaded);
		const pictures = order.length === 3 ? [await photograph(...order)] : await paint(...order);
		self.postMessage([order, pictures], pictures.map((pixels) => pixels.buffer));
	} catch (error) {
		self.postMessage([order, String(error)]);
	}
};
