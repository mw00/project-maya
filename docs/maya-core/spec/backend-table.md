# Device operations and model steps

The device library and host are built together. Check the backend major and exact table
size before probing or creating a context. The package loader also checks the build
identity. The library owns its static table and every context it returns. Release the
context before unloading the library. Calls return a null error pointer on success.
Copy a failure message before the next call on the same thread. Exceptions stay on
their originating side. Device pointers and integer event and graph handles are opaque.

Each kernel family takes a queue and a borrowed, trivially copyable argument record.
The host supplies the activation class, fast arithmetic, prompt, verification,
rebuilt-kernel and head flags with the launch. The implementation may retain device
addresses for queued work but must finish reading the record during submission.
Scratch reservations happen before capture. Device information includes physical and
effective compute units, memory limits and the measured capabilities for load-time
packing. The host selects class masks and repacking under the existing quality and
repeatability rules.

The context remembers the first use of fast arithmetic across partitions.
Each queue receives a snapshot at step start and when selecting a matrix class.

A missing optional launcher or a declined shape leaves the canonical operation to the
caller. A multi-projection request carries an ordered array sharing one input. Its
fallback issues the same projections in order. At the module boundary the first
supported group maps the side embedding to its key and value slots. The host
validates the ordered roles before executing the projections. Other groups
are internal to the attention, recurrence, mixer and expert blocks. A residual write may combine streams
and request normalisation for the next mixer. The executor may fold this into the
expert output only when the intermediate is unobserved. Steering, taps, layer splits
and side-table input constrain these choices.

A built-in module describes a layer interval through the same versioned callbacks as
a loadable module. It chooses the layer sequence from immutable shape information.
The executor owns scratch, weights, state, device selection and synchronisation.
It can capture an entire device interval, replay graphs around host expert work, or
submit eagerly. The processor implementation follows the same model order. Device
and processor implementations retain their arithmetic and their existing data layouts.

Compare the ordered launch records on a host double against the previous scheduler.
Check output IDs and every score byte separately for each host toolchain. Device
graph replay, counters, exactness and throughput require independent hardware runs.
