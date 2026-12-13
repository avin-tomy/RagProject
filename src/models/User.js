import mongoose from 'mongoose';

const userSchema = new mongoose.Schema({
    name: { type: String, required: true, trim: true },
    email: { type: String, required: true, unique: true, lowercase: true, trim: true },
    passwordHash: { type: String, required: true },
    // Pinecone namespace in the shared index and Neo4j `indexName` scope.
    tenantKey: { type: String, required: true },
}, { timestamps: true });

export const User = mongoose.model('User', userSchema);
